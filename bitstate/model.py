"""Two-layer BitState with a tied binary codebook and Q=127 states."""

import torch
from torch import nn

from ._integer_ops import bipolar_binary_matmul, signed_integer_bipolar_matmul

Q = 127
LAYERS = 2


def signed(bits):
    return 2 * bits.to(torch.int32) - 1


def rounded_divide(values, divisor):
    magnitude = torch.div(values.abs() + divisor // 2, divisor, rounding_mode="floor")
    return torch.where(values < 0, -magnitude, magnitude).to(torch.int32)


def ste(hard, proxy):
    return proxy + (hard.to(proxy.dtype) - proxy).detach()


class BitState(nn.Module):
    def __init__(self, vocab_size, width, scale, gate_bound, candidate_temp, gate_temp, lm_temp):
        super().__init__()
        self.scale = scale
        self.gate_bound = gate_bound
        self.candidate_temp = candidate_temp
        self.gate_temp = gate_temp
        self.lm_temp = lm_temp
        generator = torch.Generator(device="cpu").manual_seed(1)

        def permanence(*shape):
            return nn.Parameter(torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2)

        self.input_code_permanence = permanence(vocab_size, width)
        self.input_weight_permanence = permanence(LAYERS, 3, width, width)
        self.recurrent_weight_permanence = permanence(LAYERS, 3, width, width)
        self.initial_state_permanence = permanence(LAYERS, width)

    def _hard_gate(self, drive):
        return rounded_divide((drive + self.gate_bound) * Q, 2 * self.gate_bound).clamp(0, Q)

    def _hard_weights(self):
        return (
            self.input_code_permanence >= 0,
            self.input_weight_permanence >= 0,
            self.recurrent_weight_permanence >= 0,
            self.initial_state_permanence >= 0,
        )

    @torch.no_grad()
    def integer_scores(self, tokens, valid):
        """Return unscaled integer scores for evaluation."""
        codes, input_weights, recurrent_weights, initial = self._hard_weights()
        source = codes[tokens] & valid.unsqueeze(-1)
        for layer in range(LAYERS):
            projection = bipolar_binary_matmul if layer == 0 else signed_integer_bipolar_matmul
            input_drives = [projection(source, matrix) for matrix in input_weights[layer]]
            previous = signed(initial[layer]).expand(len(tokens), -1)
            outputs = []
            for position in range(tokens.shape[1]):
                active = valid[:, position, None]
                r_z, r_r, r_n = [
                    signed_integer_bipolar_matmul(previous, matrix)
                    for matrix in recurrent_weights[layer]
                ]
                x_z, x_r, x_n = [drive[:, position] for drive in input_drives]
                update = self._hard_gate(x_z + r_z)
                reset = self._hard_gate(x_r + r_r)
                candidate = self._candidate(x_n + rounded_divide(reset * r_n, Q))
                current = self._mix(update, previous, candidate)
                previous = torch.where(active, current, previous)
                outputs.append(current * active)
            source = torch.stack(outputs, dim=1)
        return signed_integer_bipolar_matmul(source, codes.T)

    def _candidate(self, drive):
        return rounded_divide(drive, self.scale).clamp(-Q, Q)

    def _mix(self, update, previous, candidate):
        return rounded_divide(update * previous + (Q - update) * candidate, Q).clamp(-Q, Q)

    def _training_scores(self, tokens, valid):
        hard_codes, hard_inputs, hard_recurrent, hard_initial = self._hard_weights()

        def parameter_proxy(parameter, bits, temperature):
            return ste(signed(bits), torch.tanh(parameter / temperature))

        codes = parameter_proxy(self.input_code_permanence, hard_codes, 0.12)
        input_weights = parameter_proxy(self.input_weight_permanence, hard_inputs, 0.18)
        recurrent_weights = parameter_proxy(self.recurrent_weight_permanence, hard_recurrent, 0.18)
        initial = parameter_proxy(self.initial_state_permanence, hard_initial, 0.12)
        active = valid.unsqueeze(-1)
        source = codes[tokens] * active

        for layer in range(LAYERS):
            input_proxy = torch.einsum("bti,gij->btgj", source, input_weights[layer])
            with torch.no_grad():
                if layer == 0:
                    hard_source = hard_codes[tokens] & active
                    hard_projection = bipolar_binary_matmul
                else:
                    hard_source = source.round().to(torch.int32)
                    hard_projection = signed_integer_bipolar_matmul
                input_hard = torch.stack([
                    hard_projection(hard_source, matrix) for matrix in hard_inputs[layer]
                ], dim=2)
            input_drives = ste(input_hard, input_proxy)
            previous = initial[layer].expand(len(tokens), -1)
            outputs = []
            for position in range(tokens.shape[1]):
                # Using views avoids a new contiguous weight bank at each time step.
                r_proxy = torch.stack([
                    previous @ recurrent_weights[layer, gate] for gate in range(3)
                ], dim=1)
                with torch.no_grad():
                    hard_previous = previous.round().to(torch.int32)
                    r_hard = torch.stack([
                        signed_integer_bipolar_matmul(hard_previous, matrix)
                        for matrix in hard_recurrent[layer]
                    ], dim=1)
                recurrent = ste(r_hard, r_proxy)
                update_drive, reset_drive, _ = (input_drives[:, position] + recurrent).unbind(dim=1)
                update_hard = self._hard_gate(update_drive.detach().round().to(torch.int32))
                reset_hard = self._hard_gate(reset_drive.detach().round().to(torch.int32))
                update = ste(update_hard, Q * torch.sigmoid(update_drive / self.gate_temp))
                reset = ste(reset_hard, Q * torch.sigmoid(reset_drive / self.gate_temp))
                recurrent_candidate = ste(
                    rounded_divide(reset_hard * r_hard[:, 2], Q),
                    reset * recurrent[:, 2] / Q,
                )
                drive = input_drives[:, position, 2] + recurrent_candidate
                hard_candidate = self._candidate(drive.detach().round().to(torch.int32))
                candidate = ste(hard_candidate, Q * torch.tanh(drive / self.candidate_temp))
                mixed = update * previous + (Q - update) * candidate
                hard_state = self._mix(update_hard, hard_previous, hard_candidate)
                enabled = active[:, position]
                current = ste(hard_state, mixed / Q) * enabled
                previous = torch.where(enabled, current, previous)
                outputs.append(current)
            source = torch.stack(outputs, dim=1)

        with torch.no_grad():
            hard_scores = signed_integer_bipolar_matmul(source.round().to(torch.int32), hard_codes.T)
        return ste(hard_scores, (source @ codes.T) * active)

    def forward(self, tokens, valid):
        if self.training and torch.is_grad_enabled():
            scores = self._training_scores(tokens, valid)
        else:
            scores = self.integer_scores(tokens, valid)
        return scores.float() / self.lm_temp
