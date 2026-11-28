"""Fixed training recipes for the paper's five benchmark settings."""

from dataclasses import dataclass
from collections.abc import Iterator

from .data import CORPORA, WINDOW

# Storage Mbit, batch-8 steps.
BUDGETS = {"8_2": (8, 1968), "32_8": (32, 7874), "32_20": (32, 19680),
           "32_40": (32, 39370), "128_32": (128, 31496)}

# Each pair is TinyStories / WikiText-103. Rows are ordered by storage.
# BitState rows give width, candidate divisor, gate bound, and A/G/T_LM.
BITSTATE = {
    8: [(639, 46, 85, 4956.658530670896, 55.09949269851852, 37.265357380640545),
        (636, 46, 85, 4945.009493342916, 54.969998999643344, 37.177777101208065)],
    32: [(1443, 69, 128, 7448.55, 82.8, 56.0),
         (1440, 69, 128, 7440.803196031931, 82.7138845320826, 55.941757654548624)],
    128: [(3070, 101, 192, 10902.95, 96.0, 93.33333333333333),
          (3066, 101, 192, 10868.6741025484, 120.69332417996343, 81.71332000761362)],
}

# Depth, width, attention heads, intermediate width, peak learning rate.
SHAPES = {
    "transformer": [
        (2, 41, 1, (192, 170), 0.003),
        (2, 125, 5, (500, 478), 0.003),
        (4, 240, 6, (975, 964), 0.002),
    ],
    "gru": [
        (2, (46, 45), 1, 0, 0.003),
        (2, (150, 148), 1, 0, 0.003),
        (2, (409, 407), 1, 0, 0.002),
    ],
    "ssm": [
        (2, 44, 4, 0, 0.003),
        (2, (172, 168), 4, 0, 0.003),
        (2, (544, 540), 4, 0, 0.002),
    ],
    "mamba3": [
        (4, 32, 4, 56, 0.003),
        (4, 88, 11, 176, 0.003),
        (4, 224, 28, 448, 0.003),
    ],
    "bitnet_1bit": [
        (2, 50, 1, 232, 0.0006),
        (2, 192, 6, (1520, 1136), 0.0006),
        (2, 704, 11, (3408, 2992), 0.0003),
    ],
    "bitnet_b158": [
        (2, (50, 48), 1, (232, 224), 0.0006),
        (2, 192, 6, (936, 640), 0.0006),
        (2, 672, 12, (2800, 2496), 0.0003),
    ],
    "matmul_free": [
        (4, 80, 1, 216, 0.0006),
        (4, 272, 1, 728, 0.0006),
        (4, (784, 776), 1, (2088, 2072), 0.0006),
    ],
    "binary_normalized": [
        (4, 256, 8, 512, 0.0001),
        (4, 608, 19, 1216, 0.0001),
        (4, 1408, 44, 2816, 0.0001),
    ],
    "ptq16": [
        (2, 72, 1, (336, 304), None),
        (2, 208, 4, (736, 704), None),
        (4, 352, 8, (1504, 1488), None),
    ],
    "ptq8": [
        (2, 104, 2, (480, 448), None),
        (2, 272, 4, (992, 944), None),
        (4, 512, 8, 2176, None),
    ],
    "ptq4": [
        (2, (152, 136), 2, 512, None),
        (2, 448, 7, (1792, 1744), None),
        (4, 704, 11, (3168, 3152), None),
    ],
    "ptq1": [(2, 424, 8, (1536, 1488), None)],
}

BF16_MODELS = {"mamba3", "matmul_free", "binary_normalized"}
TABLE_1_BUDGETS = ("8_2", "32_8", "128_32")
FIGURE_3B_BUDGETS = ("32_20", "32_40")
FIGURE_3B_MODELS = (
    "bitstate", "bitnet_1bit", "bitnet_b158", "matmul_free", "binary_normalized",
    "transformer", "gru", "ssm", "mamba3",
)
TABLE_1_MODELS = (*FIGURE_3B_MODELS, "ptq16", "ptq8", "ptq4")
CONTEXT_MODELS = ("bitstate", "gru", "ssm", "mamba3", "matmul_free",
                  "bitnet_b158", "rope_fp32", "rope_fp16")
MODELS = ("bitstate", *SHAPES, "rope_fp32", "rope_fp16")


@dataclass(frozen=True)
class Recipe:
    dataset: str
    budget: str
    model: str
    width: int
    depth: int
    heads: int
    inner: int
    lr: float
    batch: int
    steps: int
    weight_decay: float = 0.1
    lr_floor: float = 0.1
    bitstate_constants: tuple = ()
    decoder: tuple = ()
    legacy_bitnet: bool = False

    @property
    def vocab_size(self):
        return CORPORA[self.dataset].vocab_size

    @property
    def mbit(self):
        return BUDGETS[self.budget][0]

    @property
    def train_targets(self):
        return self.batch * self.steps * (WINDOW - 1)

    @property
    def ptq_bits(self):
        return int(self.model[3:]) if self.model.startswith("ptq") else None

    @property
    def bf16(self):
        return self.model in BF16_MODELS


def recipe(dataset, budget, model):
    mbit, steps = BUDGETS[budget]
    scale = (8, 32, 128).index(mbit)
    wiki = dataset == "wikitext103"
    if model == "bitstate":
        width, *constants = BITSTATE[mbit][wiki]
        decay = {"32_20": 0.04, "32_40": 0.02, "128_32": 0.025}.get(budget, 0.1)
        return Recipe(dataset, budget, model, width, 2, 1, 0, 0.006, 8, steps,
                      decay, 2 ** -16, tuple(constants))

    if model == "rope_fp32":
        return Recipe(dataset, budget, model, 128, 2, 4, (320, 304)[wiki], 0.003, 8, steps)
    if model == "rope_fp16":
        inner = (672, 656)[wiki]
        count = CORPORA[dataset].vocab_size * 192 + 2 * (4 * 192**2 + 3 * 192 * inner + 2 * 192) + 192
        return Recipe(dataset, budget, model, 192, 2, 6, inner,
                      0.003 * (1_000_000 / count) ** 0.25, 8, steps)

    def for_dataset(pair):
        return pair[wiki] if isinstance(pair, tuple) else pair

    depth, width, heads, inner, lr = map(for_dataset, SHAPES[model][scale])
    if model.startswith("ptq"):
        # Tied GPT-2 embeddings, trainable position table, attention/MLP, and norms.
        count = (CORPORA[dataset].vocab_size + WINDOW + 2) * width
        count += depth * (4 * width**2 + 2 * width * inner + 9 * width + inner)
        lr = 0.003 * (1_000_000 / count) ** 0.25
    if not wiki and model == "bitnet_1bit" and budget in ("32_20", "32_40"):
        inner = 1616
    legacy = not wiki and model == "bitnet_1bit" and budget in ("32_8", "128_32")
    batch = 8
    if model not in BF16_MODELS and budget in ("32_20", "32_40"):
        batch, steps = 16, steps // 2
    floor = 0.5 if mbit == 128 and model.startswith("bitnet") else 0.1
    decay = 0.0 if model == "binary_normalized" else 0.1
    decoder = ((1376, 672), (3232, 1632), (7520, 3744))[scale] if model == "binary_normalized" else ()
    return Recipe(dataset, budget, model, width, depth, heads, inner, lr,
                  batch, steps, decay, floor, decoder=decoder, legacy_bitnet=legacy)


def recipes(
    dataset="all", budget="all", model="all", *, context=False, table_1=False, figure_3b=False,
) -> Iterator[Recipe]:
    settings, families = BUDGETS, MODELS
    if context:
        settings, families = ("32_8",), CONTEXT_MODELS
    elif table_1:
        settings, families = TABLE_1_BUDGETS, TABLE_1_MODELS
    elif figure_3b:
        settings, families = FIGURE_3B_BUDGETS, FIGURE_3B_MODELS
    if budget != "all":
        settings = (budget,) if budget in settings else ()
    if model != "all":
        families = (model,) if model in families else ()
    for name in CORPORA if dataset == "all" else (dataset,):
        for setting in settings:
            for family in families:
                if family == "ptq1" and setting != "8_2":
                    continue
                if family.startswith("rope") and setting != "32_8":
                    continue
                yield recipe(name, setting, family)
