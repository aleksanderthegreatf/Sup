import argparse
import ast
import json
import math
import operator
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# 1. Config & Subword BPE Tokenizer
# -----------------------------
@dataclass
class ModelConfig:
    vocab_size: int = 1024
    block_size: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1


class BPETokenizer:
    """Self-contained byte-level BPE tokenizer (no external tokenizer libraries needed)."""

    def __init__(self, target_vocab_size: int = 1024):
        self.target_vocab_size = max(256, target_vocab_size)
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str) -> None:
        ids = list(text.encode("utf-8", errors="replace"))
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        num_merges = self.target_vocab_size - 256

        for i in range(num_merges):
            if len(ids) < 2:
                break
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            ids = self._merge_pair(ids, pair, new_id)

    @staticmethod
    def _merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8", errors="replace"))
        while len(ids) >= 2:
            counts = Counter(zip(ids, ids[1:]))
            best_pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids if i in self.vocab)
        return raw.decode("utf-8", errors="replace")

    def state_dict(self) -> dict:
        return {
            "target_vocab_size": self.target_vocab_size,
            "merges": [[p[0], p[1], idx] for p, idx in self.merges.items()],
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "BPETokenizer":
        tok = cls(target_vocab_size=state["target_vocab_size"])
        for a, b, idx in state["merges"]:
            tok.merges[(a, b)] = idx
            tok.vocab[idx] = tok.vocab[a] + tok.vocab[b]
        return tok


# -----------------------------
# 2. Tiny Decoder Transformer
# -----------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1, 1, cfg.block_size, cfg.block_size
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyUKMathLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            idx = idx[:, -self.cfg.block_size :]
            if targets is not None:
                targets = targets[:, -self.cfg.block_size :]
            T = idx.shape[1]

        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 120,
        temperature: float = 0.7,
        top_k: int = 40,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# -----------------------------
# 3. Safe AST Calculator & Unambiguous UK English Normaliser
# -----------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expr: str) -> str:
    """Evaluate arithmetic expressions safely without eval()."""
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    cleaned = re.sub(r"[^0-9+\-*/().%\s]", "", cleaned)
    if not cleaned:
        return "Invalid expression."

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _SAFE_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported operation")

    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval(tree)
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return f"{result:.10g}" if isinstance(result, float) else str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


# Only includes lexically unambiguous US -> UK mappings.
# POS-ambiguous words (practice/practise, license/licence, check/cheque,
# tire/tyre, program/programme) are excluded so noun/verb roles aren't corrupted.
UNAMBIGUOUS_US_TO_UK = {
    "color": "colour",
    "colors": "colours",
    "colored": "coloured",
    "coloring": "colouring",
    "colorful": "colourful",
    "flavor": "flavour",
    "flavors": "flavours",
    "flavored": "flavoured",
    "honor": "honour",
    "honors": "honours",
    "honored": "honoured",
    "honorable": "honourable",
    "humor": "humour",
    "humorous": "humorous",
    "labor": "labour",
    "labors": "labours",
    "neighbor": "neighbour",
    "neighbors": "neighbours",
    "neighborhood": "neighbourhood",
    "behavior": "behaviour",
    "behaviors": "behaviours",
    "behavioral": "behavioural",
    "favor": "favour",
    "favors": "favours",
    "favorite": "favourite",
    "favorites": "favourites",
    "favorable": "favourable",
    "center": "centre",
    "centers": "centres",
    "centered": "centred",
    "meter": "metre",
    "meters": "metres",
    "kilometer": "kilometre",
    "kilometers": "kilometres",
    "centimeter": "centimetre",
    "centimeters": "centimetres",
    "millimeter": "millimetre",
    "millimeters": "millimetres",
    "liter": "litre",
    "liters": "litres",
    "theater": "theatre",
    "theaters": "theatres",
    "fiber": "fibre",
    "fibers": "fibres",
    "organize": "organise",
    "organized": "organised",
    "organizing": "organising",
    "organization": "organisation",
    "organizations": "organisations",
    "realize": "realise",
    "realized": "realised",
    "realizing": "realising",
    "realization": "realisation",
    "recognize": "recognise",
    "recognized": "recognised",
    "recognizing": "recognising",
    "recognition": "recognition",
    "analyze": "analyse",
    "analyzed": "analysed",
    "analyzing": "analysing",
    "apologize": "apologise",
    "apologized": "apologised",
    "criticize": "criticise",
    "criticized": "criticised",
    "emphasize": "emphasise",
    "emphasized": "emphasised",
    "specialize": "specialise",
    "specialized": "specialised",
    "defense": "defence",
    "offense": "offence",
    "pretense": "pretence",
    "catalog": "catalogue",
    "catalogs": "catalogues",
    "dialog": "dialogue",
    "dialogs": "dialogues",
    "traveling": "travelling",
    "traveled": "travelled",
    "traveler": "traveller",
    "travelers": "travellers",
    "canceled": "cancelled",
    "canceling": "cancelling",
    "modeling": "modelling",
    "modeled": "modelled",
    "labeled": "labelled",
    "labeling": "labelling",
    "jewelry": "jewellery",
    "gray": "grey",
    "aluminum": "aluminium",
    "skeptic": "sceptic",
    "skeptical": "sceptical",
    "skepticism": "scepticism",
    "maneuver": "manoeuvre",
    "maneuvers": "manoeuvres",
    "pediatric": "paediatric",
    "encyclopedia": "encyclopaedia",
    "aging": "ageing",
    "judgment": "judgement",
    "fulfill": "fulfil",
    "enrollment": "enrolment",
    "skillful": "skilful",
}


def enforce_uk_english(text: str) -> str:
    """Convert unambiguous US spellings to British English while preserving case."""
    def _replace(match: re.Match) -> str:
        word = match.group(0)
        uk = UNAMBIGUOUS_US_TO_UK.get(word.lower())
        if not uk:
            return word
        if word.isupper():
            return uk.upper()
        if word[0].isupper():
            return uk.capitalize()
        return uk

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in UNAMBIGUOUS_US_TO_UK) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(_replace, text)


# -----------------------------
# 4. Wikipedia Search (Full Search + Extract Fallback)
# -----------------------------
def _wiki_get(params: dict) -> dict:
    query_str = urllib.parse.urlencode(params)
    url = f"https://en.wikipedia.org/w/api.php?{query_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "UKMathWikiAgent/3.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_wikipedia(query: str, sentences: int = 3) -> str:
    """Search Wikipedia using full-text search first, then fetch the top page extract."""
    try:
        search_payload = _wiki_get(
            {
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "srlimit": "3",
            }
        )
        hits = search_payload.get("query", {}).get("search", [])
        if not hits:
            return "No Wikipedia results found."

        best_title = hits[0]["title"]
        extract_payload = _wiki_get(
            {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exsentences": str(sentences),
                "titles": best_title,
                "redirects": "1",
            }
        )
        pages = extract_payload.get("query", {}).get("pages", {})
        for _, page in pages.items():
            extract = page.get("extract")
            if extract:
                return f"{best_title}: {extract.strip()}"

        snippet = re.sub(r"<[^>]+>", "", hits[0].get("snippet", "")).strip()
        return f"{best_title}: {snippet}" if snippet else "No Wikipedia summary found."
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


# -----------------------------
# 5. Corpus Builder & Training
# -----------------------------
def fetch_uk_wiki_corpus(topics: List[str], out_path: str) -> str:
    """Optionally download British English Wikipedia articles to build a training corpus."""
    articles = []
    for topic in topics:
        text = search_wikipedia(topic, sentences=10)
        if not text.startswith("Wikipedia lookup failed") and not text.startswith("No Wikipedia"):
            articles.append(enforce_uk_english(text))
    combined = "\n\n".join(articles)
    if combined:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(combined)
    return combined


DEFAULT_UK_TOPICS = [
    "United Kingdom",
    "British English",
    "London",
    "Alan Turing",
    "Isaac Newton",
    "Ada Lovelace",
    "Royal Society",
    "University of Oxford",
    "University of Cambridge",
    "BBC",
    "Industrial Revolution",
    "Mathematics",
]



PROSE_LESSONS = [
    "The United Kingdom is made up of England, Scotland, Wales and Northern Ireland. London is the capital of England and the largest city in the United Kingdom. Edinburgh is the capital of Scotland, Cardiff is the capital of Wales, and Belfast is the capital of Northern Ireland.",
    "Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius. Rain falls when water vapour in the clouds cools and condenses into droplets. The sun is a star that gives the Earth light and warmth every day.",
    "William Shakespeare was an English playwright who wrote Romeo and Juliet, Hamlet and Macbeth. Charles Dickens was a famous English novelist who wrote Oliver Twist and A Christmas Carol. Jane Austen wrote Pride and Prejudice, one of the most loved novels in the English language.",
    "Isaac Newton formulated the laws of motion and the law of universal gravitation. Albert Einstein developed the theory of relativity. Marie Curie was a pioneering scientist who studied radioactivity and won two Nobel Prizes.",
    "To make a cup of tea, boil fresh water in a kettle, warm the pot, add one teaspoon of tea leaves per person, and let it brew for three minutes. Pour the tea through a strainer, then add milk if you like. Most people in Britain enjoy a cup of tea in the afternoon.",
    "The River Thames flows through southern England and passes through London. The Nile is the longest river in Africa, and the Amazon carries more water than any other river in the world. Mount Everest, on the border of Nepal and China, is the highest mountain above sea level.",
    "A sentence usually begins with a capital letter and ends with a full stop, a question mark or an exclamation mark. Every proper sentence needs a subject and a verb. A paragraph is a group of sentences about one main idea.",
    "Addition combines numbers, subtraction takes one number away from another, multiplication adds a number to itself repeatedly, and division splits a number into equal groups. To work out the area of a rectangle, multiply its length by its width. The answer to an addition sum is called the sum, and the answer to a multiplication is called the product.",
    "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make their own food and release oxygen. Bees carry pollen from flower to flower, which helps plants produce fruit and seeds. Trees take in carbon dioxide and give out the oxygen we breathe.",
    "The Second World War began in 1939 and ended in 1945. The First World War lasted from 1914 to 1918. The Great Fire of London happened in 1666 and destroyed much of the old city.",
    "A healthy diet includes plenty of fruit and vegetables, some protein such as fish, eggs or beans, and wholegrain bread or rice. Drinking water keeps the body working well. Regular exercise, such as walking, swimming or cycling, keeps the heart strong.",
    "Mammals are warm-blooded animals that feed their young on milk. Birds have feathers and most of them can fly. Fish breathe through gills and live in water. Insects have six legs and their bodies are divided into three parts.",
    "The Eurotunnel carries trains beneath the English Channel between Folkestone and Calais. The London Underground, which locals call the Tube, is the oldest underground railway in the world. Trains in Britain run on the left-hand track.",
    "Good manners matter: say please when you ask for something, thank you when you receive it, and excuse me when you interrupt. Listen carefully when others speak, and wait your turn before you answer.",
    "The moon travels around the Earth, and the Earth travels around the sun. The Earth spins on its axis once every twenty-four hours, which gives us day and night. A leap year happens every four years and adds a day to February.",
    "Australia is both a country and a continent, and its capital is Canberra. Canada is the second largest country in the world by area. India has more people than any other country. Brazil is famous for the Amazon rainforest and carnival in Rio de Janeiro.",
    "Music is organised sound. An orchestra contains strings, woodwind, brass and percussion. Beethoven wrote nine symphonies even after he lost his hearing. The violin has four strings and is played with a bow.",
    "Recycling saves energy and raw materials. Glass, paper, metal and some plastics can be recycled again and again. Switching off lights you are not using saves electricity. Walking or cycling instead of driving keeps the air cleaner.",
    "The internet connects computers all over the world, and a web browser is a programme used to visit websites. A password protects your account, so never share it with anyone. Always check that a message is genuine before you click a link.",
    "In Britain, drivers keep to the left and pedestrians look right before crossing. A red traffic light means stop, an amber light means wait, and a green light means go. Always wear a seatbelt, and children ride in car seats.",
    "The British summer is warm and the winter is cool, with rain possible in every season. Snow is most common in the Scottish mountains. Spring brings blossom and longer days, while autumn paints the leaves gold and brown.",
    "Dinosaurs lived on Earth millions of years ago and died out long before people appeared. Fossils are the remains of ancient plants and animals preserved in rock. Scientists called palaeontologists dig up fossils to learn about the past.",
    "Bread is made from flour, water, yeast and salt. The yeast makes the dough rise, and the oven bakes the loaf until the crust is golden. A traditional full English breakfast includes eggs, bacon, sausages, baked beans and toast.",
    "Football is the most popular sport in the world; each team has eleven players and the goalkeeper guards the net. Cricket is played with a bat and ball over five days in a Test match. Wimbledon, the famous tennis championship, is played on grass in London every summer.",
    "A library is a quiet place where you may borrow books free of charge. A dictionary explains what words mean and how to spell them. An atlas is a book of maps. Reading a little every day improves your vocabulary and your writing.",
    "The Prime Minister leads the government of the United Kingdom and lives at Number Ten Downing Street. Parliament makes the country's laws and meets at the Palace of Westminster. Laws are debated in the House of Commons and the House of Lords.",
    "Salt dissolves in water, but sand does not. Iron rusts when it meets air and moisture. Magnets attract objects made of iron or steel. Sound travels faster through water than through air, and light travels faster than sound, which is why you see lightning before you hear thunder.",
    "Kindness costs nothing: hold the door for the person behind you, help a neighbour with heavy bags, and speak politely to everyone. A good friend keeps promises, tells the truth and forgives mistakes.",
    "The sunrise marks the beginning of the day and the sunset its end. Farmers plough the fields in spring, sow the seed, and harvest the crops in autumn. Sheep graze on the hillsides of Wales and Yorkshire, and cows graze in the meadows of the west country.",
    "Writing well means thinking clearly. Plan your ideas, write them in complete sentences, and check your spelling and punctuation before you finish. Read your work aloud; if a sentence is hard to say, it is usually hard to read.",
]

def build_training_corpus(
    extra_file: Optional[str] = None,
    fetch_wiki: bool = False,
    cache_path: str = "data/uk_corpus.txt",
) -> str:
    parts: List[str] = []

    if extra_file and os.path.exists(extra_file):
        with open(extra_file, "r", encoding="utf-8") as f:
            parts.append(enforce_uk_english(f.read()))

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            parts.append(enforce_uk_english(f.read()))
    elif fetch_wiki:
        print("Downloading British English Wikipedia articles for training corpus...")
        fetched = fetch_uk_wiki_corpus(DEFAULT_UK_TOPICS, cache_path)
        if fetched:
            parts.append(fetched)

    tool_examples = [
        "Q: What is 137 * 214?\nA: [CALC: 137 * 214]\n[CALC_RESULT]: 29318\nA: 29318.\n",
        "Q: Calculate (482 + 918) / 14.\nA: [CALC: (482 + 918) / 14]\n[CALC_RESULT]: 100\nA: 100.\n",
        "Q: Who invented the telephone?\nA: [WIKI: who invented the telephone]\n[WIKI_RESULT]: Alexander Graham Bell was a Scottish-born inventor.\nA: Alexander Graham Bell is credited with patenting the first practical telephone.\n",
        "Q: Tell me about Alan Turing.\nA: [WIKI: Alan Turing]\n[WIKI_RESULT]: Alan Mathison Turing was an English mathematician and computer scientist.\nA: Alan Turing was an English mathematician and pioneering computer scientist.\n",
    ]
    for us, uk in UNAMBIGUOUS_US_TO_UK.items():
        tool_examples.append(f"Q: How do you spell {us} in British English?\nA: {uk.capitalize()}.\n")

    parts.extend(tool_examples * 60)
    parts.extend(PROSE_LESSONS * 100)
    for a in range(1, 41):
        for b in range(1, 26):
            parts.append(f"Q: What is {a} x {b}?\nA: {a * b}.\n")
            parts.append(f"Q: What is {a} + {b}?\nA: {a + b}.\n")
            parts.append(f"Q: What is {a} - {b}?\nA: {a - b}.\n")
            if b and a % b == 0:
                parts.append(f"Q: What is {a} divided by {b}?\nA: {a // b}.\n")
    return "\n".join(parts)


def train_model(
    checkpoint_path: str,
    steps: int = 1500,
    batch_size: int = 32,
    lr: float = 3e-4,
    vocab_size: int = 1024,
    corpus_file: Optional[str] = None,
    fetch_wiki: bool = False,
    total_steps: int = 10000,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.path.exists(checkpoint_path):
        try:
            prev = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if int(prev.get("steps_done", 0)) >= total_steps:
                print(f"TRAINING COMPLETE: {prev.get('steps_done')}/{total_steps} steps - nothing to do")
                return
        except Exception:
            pass
    text = build_training_corpus(extra_file=corpus_file, fetch_wiki=fetch_wiki)

    tok = None
    ckpt = None
    start_step = 0
    if os.path.exists(checkpoint_path):
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            tok = BPETokenizer.from_state_dict(ckpt["tokenizer"])
            print(f"Loaded checkpoint tokenizer ({len(tok.vocab)} tokens)")
        except Exception as exc:
            print("Checkpoint load failed; training a new tokenizer:", exc)
            tok = None
    if tok is None:
        tok = BPETokenizer(target_vocab_size=vocab_size)
        tok.train(text)

    actual_vocab = len(tok.vocab)
    data = torch.tensor(tok.encode(text), dtype=torch.long)

    cfg = ModelConfig(vocab_size=actual_vocab)
    if len(data) <= cfg.block_size + 1:
        raise ValueError("Training corpus is too small. Provide a larger --corpus file or pass --fetch-wiki.")

    model = TinyUKMathLM(cfg).to(device)
    if (ckpt is not None
            and ckpt.get("cfg", {}).get("vocab_size") == actual_vocab
            and ckpt.get("cfg", {}).get("block_size") == cfg.block_size):
        model.load_state_dict(ckpt["model_state"])
        start_step = int(ckpt.get("steps_done", 0))
        print(f"Resuming training from checkpoint at {start_step} steps")
    else:
        print("No compatible checkpoint; training fresh")

    if start_step >= total_steps:
        print(f"TRAINING COMPLETE: {start_step}/{total_steps} steps - nothing to do")
        return
    steps = min(steps, total_steps - start_step)
    print(f"training {steps} steps: {start_step} -> {start_step + steps} (cap {total_steps})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    max_start = len(data) - cfg.block_size - 1
    model.train()
    for step in range(1, steps + 1):
        starts = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([data[s : s + cfg.block_size] for s in starts]).to(device)
        y = torch.stack([data[s + 1 : s + cfg.block_size + 1] for s in starts]).to(device)

        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 250 == 0 or step == 1:
            print(f"step {start_step + step}/{start_step + steps} | loss {loss.item():.4f} | vocab {actual_vocab} | device {device}")

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    torch.save(
        {
            "cfg": cfg.__dict__,
            "tokenizer": tok.state_dict(),
            "tokenizer_hash": hashlib.sha256(repr(sorted(tok.state_dict().items(), key=str)).encode()).hexdigest(),
            "model_state": model.state_dict(),
            "steps_done": start_step + steps,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


# -----------------------------
# 6. Intent-Guarded Router + Agent Loop
# -----------------------------
def load_model(checkpoint_path: str, device: str) -> Tuple[TinyUKMathLM, BPETokenizer]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt["cfg"])
    tok = BPETokenizer.from_state_dict(ckpt["tokenizer"])
    model = TinyUKMathLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok


_MATH_INTENT_RE = re.compile(
    r"\b(what is|what's|whats|calculate|compute|solve|evaluate|sum of|product of|divide|multiply|add|subtract|equals)\b|[=?]",
    re.IGNORECASE,
)


def extract_math_expression(prompt: str) -> Optional[str]:
    """Extract an arithmetic expression only when math intent is clear (avoids '1914-1918' date ranges)."""
    cleaned = prompt.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    cleaned = re.sub(r"\b(times|multiplied by)\b", "*", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bdivided by\b", "/", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bplus\b", "+", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bminus\b", "-", cleaned, flags=re.IGNORECASE)
    has_intent = bool(_MATH_INTENT_RE.search(cleaned))

    # Match standalone arithmetic expression (entire string is numbers/operators)
    pure_expr = re.fullmatch(r"[0-9\s+\-*/().%]+", cleaned)
    if pure_expr:
        candidate = pure_expr.group(0).strip()
        # Reject unspaced '1914-1918' style year ranges unless explicit math intent exists
        if re.fullmatch(r"\d{4}-\d{4}", candidate):
            return None
        if re.search(r"[+\-*/%]", candidate):
            return candidate

    if not has_intent:
        return None

    match = re.search(r"(\(?[0-9][0-9\s+\-*/().%]*[+\-*/%][0-9\s+\-*/().%]*[0-9)])", cleaned)
    if not match:
        return None

    candidate = match.group(1).strip()
    # Still guard against hyphenated year ranges like "What happened in 1914-1918?"
    if re.fullmatch(r"\d{4}-\d{4}", candidate):
        return None
    return candidate


def looks_like_fact_query(prompt: str) -> bool:
    p = prompt.strip().lower()
    starters = (
        "who ",
        "what ",
        "where ",
        "when ",
        "why ",
        "how ",
        "tell me about",
        "define ",
        "explain ",
        "history of",
    )
    return p.startswith(starters) or "?" in p


_FACT_QUERY_STRIP_RE = re.compile(
    r"^(please\s+)?(can you\s+|could you\s+)?"
    r"(tell me about|who (was|were|is|are)|what (is|are|was|were)|"
    r"where (is|was|are)|when (did|was|is)|define|explain|history of|describe)\s+",
    re.IGNORECASE,
)


def fact_query_topic(prompt: str) -> str:
    """Strip question wording so 'Tell me about Ada Lovelace' searches 'Ada Lovelace'."""
    topic = prompt.strip().rstrip("?").strip()
    topic = _FACT_QUERY_STRIP_RE.sub("", topic).strip()
    return topic if topic else prompt.strip()


REPLY_CHAR_LIMIT = 64


def cap_reply(text: str, limit: int = REPLY_CHAR_LIMIT) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:-")


def ask_agent(model: TinyUKMathLM, tok: BPETokenizer, prompt: str, max_tool_calls: int = 2) -> str:
    # 1. Intent-guarded pre-routing for exact maths
    math_expr = extract_math_expression(prompt)
    if math_expr:
        ans = safe_calculate(math_expr)
        if not ans.startswith("Calculation error") and not ans.startswith("Invalid"):
            return enforce_uk_english(f"{math_expr} = {ans}")

    # 2. Check direct US -> UK spelling lookup queries
    spell_match = re.search(r"spell\s+['\"]?([a-zA-Z]+)['\"]?", prompt, re.IGNORECASE)
    if spell_match:
        word = spell_match.group(1).lower()
        if word in UNAMBIGUOUS_US_TO_UK:
            return f"In British English, '{word}' is spelt '{UNAMBIGUOUS_US_TO_UK[word]}'."

    # 3. Model generation with [CALC: ...] and [WIKI: ...] tool loop + search fallback
    device = next(model.parameters()).device
    conversation = f"System: Reply in British English.\nQ: {prompt}\nA: "
    used_wiki = False

    for _ in range(max_tool_calls + 1):
        prompt_ids = tok.encode(conversation)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out_ids = model.generate(ids, max_new_tokens=90, temperature=0.7)[0].tolist()
        completion = tok.decode(out_ids[len(prompt_ids) :]).split("\nQ:")[0]

        calc_match = re.search(r"\[CALC:\s*([^\]]+)\]", completion)
        if calc_match:
            expr = calc_match.group(1).strip()
            res = safe_calculate(expr)
            conversation += f"[CALC: {expr}]\n[CALC_RESULT]: {res}\nA: "
            continue

        wiki_match = re.search(r"\[WIKI:\s*([^\]]+)\]", completion)
        if wiki_match:
            topic = wiki_match.group(1).strip()
            fact = search_wikipedia(topic)
            used_wiki = True
            conversation += f"[WIKI: {topic}]\n[WIKI_RESULT]: {fact}\nA: "
            continue

        clean_reply = completion.strip()
        # Fallback: if the small model didn't emit [WIKI:] on a factual question, search directly
        if not used_wiki and looks_like_fact_query(prompt):
            fact = search_wikipedia(fact_query_topic(prompt))
            if not fact.startswith("No Wikipedia") and not fact.startswith("Wikipedia lookup failed"):
                return cap_reply(enforce_uk_english(fact))
        return cap_reply(enforce_uk_english(clean_reply))

    return cap_reply(enforce_uk_english(conversation.split("A: ")[-1].strip()))


def main() -> None:
    parser = argparse.ArgumentParser(description="UK English + Maths + Wikipedia AI Agent v3")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--ckpt", default="checkpoints/uk_math_wiki_v3.pt")
    p_train.add_argument("--steps", type=int, default=1500)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--vocab-size", type=int, default=1024)
    p_train.add_argument("--corpus", default=None, help="Path to local .txt corpus")
    p_train.add_argument("--fetch-wiki", action="store_true", help="Fetch British English Wikipedia articles for training")
    p_train.add_argument("--total-steps", type=int, default=10000, help="Hard training cap")

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("--ckpt", default="checkpoints/uk_math_wiki_v3.pt")

    p_wiki = sub.add_parser("wiki")
    p_wiki.add_argument("query")

    p_calc = sub.add_parser("calc")
    p_calc.add_argument("expression")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.cmd == "train":
        train_model(
            args.ckpt,
            args.steps,
            args.batch_size,
            args.lr,
            args.vocab_size,
            args.corpus,
            args.fetch_wiki,
            args.total_steps,
        )
    elif args.cmd == "wiki":
        print(enforce_uk_english(search_wikipedia(args.query)))
    elif args.cmd == "calc":
        print(safe_calculate(args.expression))
    elif args.cmd == "chat":
        if not os.path.exists(args.ckpt):
            print(f"Checkpoint not found at {args.ckpt}. Run `train` first.")
            return
        model, tok = load_model(args.ckpt, device)
        print("Ready (Ctrl+C to exit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                continue
            print("Agent:", ask_agent(model, tok, q))


if __name__ == "__main__":
    main()
