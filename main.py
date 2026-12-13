"""
Train a character-level BART denoising model on a pre-built input/output
text pair, using every GPU available (DataParallel), mixed precision (fp16),
GPU-resident data and a warmup + cosine learning-rate schedule.

Expected project layout:
    project_folder/
        main.py
        bart_model.py
        Data/input.txt    # already-masked (corrupted) text
        Data/output.txt   # the clean text the model should reconstruct

Install dependencies:
    pip install torch numpy

Run:
    python main.py

This is a from-scratch educational BART-style implementation, not pretrained BART.
"""

import time
import random
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bart_model import BART


# --------------------------- CONFIGURATION ---------------------------

INPUT_PATH = "Data/Input.txt"     # masked / corrupted text
OUTPUT_PATH = "Data/Output.txt"   # expected clean text
# How masks appear inside input.txt. Every occurrence is turned into the
# <MASK> token id. Set to "" if your input file has no literal mask string.
MASK_STRING = "<MASK>"
VAL_FRACTION = 0.02          # last 2% of the aligned pair is used for validation

# New folder so the earlier (smaller) run in bart_runs is never overwritten.
OUTPUT_DIR = Path("bart_runs_v2")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SAMPLES_DIR = OUTPUT_DIR / "generated_samples"

SEED = 1337
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"   # fp16 mixed precision (T4 has fp16 tensor cores)

# BATCH_SIZE is the TOTAL batch; with 2 GPUs each one processes half.
BATCH_SIZE = 256
BLOCK_SIZE = 128
MAX_ITERS = 50301
EVAL_INTERVAL = 1000
EVAL_ITERS = 20
SAVE_INTERVAL = 5000

N_EMBED = 512
N_HEADS = 8
N_ENCODER_LAYERS = 6
N_DECODER_LAYERS = 6
DROPOUT = 0.1
LEARNING_RATE = 3e-4
WARMUP_ITERS = 1000
MIN_LR_RATIO = 0.1           # cosine decays down to LEARNING_RATE * this
MAX_POSITIONS = 256
GENERATION_CHUNKS = 12       # passage length = chunks x BLOCK_SIZE (12 x 128 = 1536 chars)
SAMPLE_PREVIEW_CHARS = 600   # how much of each sample is also printed to the console

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<MASK>", "<UNK>"]
PAD_ID, BOS_ID, MASK_ID, UNK_ID = range(len(SPECIAL_TOKENS))


# --------------------------- REPRODUCIBILITY ---------------------------

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------- DATA ---------------------------

def resolve_path(path):
    """Find the file even if capitalisation differs (Linux is case-sensitive)."""
    path = Path(path)
    if path.exists():
        return path
    folder = path.parent
    if folder.exists():
        for candidate in folder.iterdir():
            if candidate.name.lower() == path.name.lower():
                return candidate
    return None


def read_file(path):
    resolved = resolve_path(path)
    if resolved is None:
        folder = Path(path).parent
        listing = sorted(p.name for p in folder.iterdir()) if folder.exists() else "folder not found"
        raise FileNotFoundError(
            f"Could not find '{path}'. Contents of '{folder}': {listing}"
        )
    with open(resolved, "r", encoding="utf-8") as file:
        return file.read()


def text_to_codepoints(text):
    """Whole string -> numpy array of Unicode code points (fast, no Python loop)."""
    return np.frombuffer(text.encode("utf-32-le", errors="surrogatepass"), dtype=np.uint32)


def pick_sentinel(*texts):
    """A private-use character that appears in none of the texts."""
    for codepoint in range(0xE000, 0xF8FF):
        char = chr(codepoint)
        if not any(char in text for text in texts):
            return char
    raise ValueError("Could not find an unused sentinel character.")


def encode_codepoints(codepoints, vocabulary, mask_codepoint=None, chunk=20_000_000):
    """Map code points to token ids with a vectorised lookup. Unknown -> UNK_ID."""
    vocab_cps = np.array([ord(t) for t in vocabulary[len(SPECIAL_TOKENS):]], dtype=np.uint32)
    order = np.argsort(vocab_cps)
    sorted_cps = vocab_cps[order]

    ids = np.empty(len(codepoints), dtype=np.int16)
    for begin in range(0, len(codepoints), chunk):
        cps = codepoints[begin:begin + chunk]
        pos = np.minimum(np.searchsorted(sorted_cps, cps), len(sorted_cps) - 1)
        found = sorted_cps[pos] == cps
        piece = np.where(found, order[pos] + len(SPECIAL_TOKENS), UNK_ID)
        if mask_codepoint is not None:
            piece[cps == mask_codepoint] = MASK_ID
        ids[begin:begin + chunk] = piece
    return ids


def load_data(fixed_vocabulary=None):
    input_text = read_file(INPUT_PATH)
    output_text = read_file(OUTPUT_PATH)

    if MASK_STRING:
        sentinel = pick_sentinel(input_text, output_text)
        input_text = input_text.replace(MASK_STRING, sentinel)   # 1 mask -> 1 character
        mask_codepoint = ord(sentinel)
    else:
        mask_codepoint = None

    input_cp = text_to_codepoints(input_text)
    output_cp = text_to_codepoints(output_text)
    del input_text, output_text

    if len(input_cp) != len(output_cp):
        raise ValueError(
            f"input and output must be aligned token-for-token, but the input has "
            f"{len(input_cp):,} tokens and the output has {len(output_cp):,}. "
            "Check MASK_STRING and that each mask replaces exactly one character."
        )

    if fixed_vocabulary is not None:
        # Resuming: must use the exact vocabulary the checkpoint was trained with.
        vocabulary = fixed_vocabulary
    else:
        seen = np.union1d(np.unique(output_cp), np.unique(input_cp))
        if mask_codepoint is not None:
            seen = seen[seen != mask_codepoint]
        vocabulary = SPECIAL_TOKENS + [chr(int(c)) for c in seen]

    if len(vocabulary) >= 32768:
        raise ValueError("Character vocabulary is too large for compact int16 storage.")

    stoi = {token: index for index, token in enumerate(vocabulary)}
    itos = {index: token for token, index in stoi.items()}

    input_np = encode_codepoints(input_cp, vocabulary, mask_codepoint)
    output_np = encode_codepoints(output_cp, vocabulary, None)
    del input_cp, output_cp

    # Keep the whole dataset on the GPU (int16) so batches are built there.
    input_ids = torch.from_numpy(input_np).to(DEVICE)
    output_ids = torch.from_numpy(output_np).to(DEVICE)
    del input_np, output_np

    cut = int(len(output_ids) * (1.0 - VAL_FRACTION))
    train_pair = (input_ids[:cut], output_ids[:cut])
    val_pair = (input_ids[cut:], output_ids[cut:])

    if len(train_pair[0]) <= BLOCK_SIZE or len(val_pair[0]) <= BLOCK_SIZE:
        raise ValueError("Not enough text in train/validation for BLOCK_SIZE.")

    return train_pair, val_pair, vocabulary, stoi, itos


_OFFSETS = {}


def get_batch(pair):
    """Choose random aligned windows on the GPU: masked source, clean target."""
    input_ids, output_ids = pair
    if DEVICE not in _OFFSETS:
        _OFFSETS[DEVICE] = torch.arange(BLOCK_SIZE, device=DEVICE)
    offsets = _OFFSETS[DEVICE]

    starts = torch.randint(
        0, len(output_ids) - BLOCK_SIZE - 1, (BATCH_SIZE,), device=DEVICE
    )
    index = starts[:, None] + offsets[None, :]

    source = input_ids[index].long()
    target = output_ids[index].long()
    bos = torch.full((BATCH_SIZE, 1), BOS_ID, dtype=torch.long, device=DEVICE)
    decoder_input = torch.cat([bos, target[:, :-1]], dim=1)
    return source, decoder_input, target


def get_lr(iteration):
    """Linear warmup, then cosine decay to MIN_LR_RATIO * LEARNING_RATE."""
    if iteration <= WARMUP_ITERS:
        return LEARNING_RATE * iteration / max(1, WARMUP_ITERS)
    progress = min(1.0, (iteration - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)


def amp_context():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP)


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


# --------------------------- EVALUATION ---------------------------

@torch.no_grad()
def estimate_metrics(model, train_pair, val_pair):
    model.eval()
    results = {}

    for name, pair in (("train", train_pair), ("val", val_pair)):
        losses = []
        correct = 0
        total = 0

        for _ in range(EVAL_ITERS):
            source, decoder_input, target = get_batch(pair)
            with amp_context():
                logits = model(source, decoder_input)
            logits = logits.float()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
            )
            losses.append(loss.item())

            predictions = logits.argmax(dim=-1)
            correct += (predictions == target).sum().item()
            total += target.numel()

        avg_loss = sum(losses) / len(losses)
        accuracy = 100.0 * correct / total
        error_rate = 100.0 - accuracy
        perplexity = math.exp(min(avg_loss, 20.0))

        results[name] = {
            "loss": avg_loss,
            "accuracy": accuracy,
            "error_rate": error_rate,
            "perplexity": perplexity,
        }

    model.train()
    return results


# --------------------------- CHECKPOINTS / GENERATION ---------------------------

def decode_ids(ids, itos):
    chars = []
    for token_id in ids:
        token = itos[int(token_id)]
        if token in SPECIAL_TOKENS:
            continue
        chars.append(token)
    return "".join(chars)


def save_checkpoint(core, optimizer, iteration, best_val_loss, vocabulary):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"checkpoint_{iteration:07d}.pt"

    checkpoint = {
        "iteration": iteration,
        "model_state_dict": core.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "vocabulary": vocabulary,
        "config": {
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "n_embed": N_EMBED,
            "n_heads": N_HEADS,
            "n_encoder_layers": N_ENCODER_LAYERS,
            "n_decoder_layers": N_DECODER_LAYERS,
            "dropout": DROPOUT,
            "max_positions": MAX_POSITIONS,
        },
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, checkpoint_path)
    # Also maintain a stable latest checkpoint for easy resuming.
    torch.save(checkpoint, CHECKPOINT_DIR / "latest.pt")
    print(f"\n[CHECKPOINT] Saved: {checkpoint_path}")


ARCHITECTURE_KEYS = ("n_embed", "n_heads", "n_encoder_layers", "n_decoder_layers", "max_positions")


def load_latest_checkpoint():
    """Return the latest checkpoint dict if it exists and matches the model config, else None."""
    path = CHECKPOINT_DIR / "latest.pt"
    if not path.exists():
        print("No existing checkpoint found. Starting from scratch.")
        return None

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        print(f"[RESUME WARNING] Could not read {path} ({error}). Starting from scratch.")
        return None

    current = {
        "n_embed": N_EMBED,
        "n_heads": N_HEADS,
        "n_encoder_layers": N_ENCODER_LAYERS,
        "n_decoder_layers": N_DECODER_LAYERS,
        "max_positions": MAX_POSITIONS,
    }
    saved = checkpoint.get("config", {})
    mismatched = [k for k in ARCHITECTURE_KEYS if saved.get(k) != current[k]]
    if mismatched:
        print(
            "[RESUME WARNING] Checkpoint architecture differs from the current settings "
            f"({', '.join(f'{k}: saved {saved.get(k)} vs now {current[k]}' for k in mismatched)}). "
            "Starting from scratch; new checkpoints will overwrite latest.pt."
        )
        return None

    print(f"Found checkpoint at iteration {checkpoint['iteration']:,}. Resuming from it.")
    return checkpoint


def restore_rng_state(checkpoint):
    try:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        random.setstate(checkpoint["python_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
            torch.cuda.set_rng_state_all([t.cpu() for t in checkpoint["cuda_rng_state_all"]])
    except Exception as error:
        print(f"[RESUME WARNING] Could not restore RNG state: {error}")


def generate_progress_sample(core, val_pair, itos, iteration):
    """
    Reconstruct a long corrupted passage by splitting it into BLOCK_SIZE chunks
    (the length the model was trained on), reconstructing every chunk, and
    joining the results in order. Saved to a file AND previewed in the console.
    """
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    try:
        input_ids, output_ids = val_pair
        passage_len = min(GENERATION_CHUNKS, (len(output_ids) - 1) // BLOCK_SIZE) * BLOCK_SIZE
        n_chunks = passage_len // BLOCK_SIZE
        start = random.randint(0, len(output_ids) - passage_len - 1)

        source_ids = input_ids[start:start + passage_len].long().tolist()
        clean_ids = output_ids[start:start + passage_len].long().tolist()

        # One batch row per chunk, so all chunks are reconstructed together.
        chunks = torch.tensor(
            [source_ids[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE] for i in range(n_chunks)],
            dtype=torch.long,
            device=DEVICE,
        )
        with amp_context():
            generated = core.generate(
                chunks,
                bos_id=BOS_ID,
                max_new_tokens=BLOCK_SIZE,
                forbidden_token_ids=[PAD_ID, BOS_ID, MASK_ID, UNK_ID],
                context_window=BLOCK_SIZE,
            )
        predicted_ids = generated[:, 1:].reshape(-1).tolist()

        output_text = decode_ids(predicted_ids, itos)
        clean_text = decode_ids(clean_ids, itos)
        source_text = "".join(
            "_" if t == MASK_ID else itos[t]
            for t in source_ids
            if itos[t] not in SPECIAL_TOKENS or t == MASK_ID
        )
        correct = sum(p == c for p, c in zip(predicted_ids, clean_ids))
        accuracy = 100.0 * correct / len(clean_ids)

        sample_path = SAMPLES_DIR / f"sample_{iteration:07d}.txt"
        with open(sample_path, "w", encoding="utf-8") as file:
            file.write(f"Iteration: {iteration}\n")
            file.write("Task: reconstruct the corrupted source text\n")
            file.write(f"Passage: {passage_len} characters in {n_chunks} chunks of {BLOCK_SIZE}\n")
            file.write(f"Character accuracy on this passage: {accuracy:.2f}%\n\n")
            file.write("CORRUPTED SOURCE (_ = mask):\n")
            file.write(source_text)
            file.write("\n\nMODEL RECONSTRUCTION:\n")
            file.write(output_text)
            file.write("\n\nORIGINAL CLEAN TEXT:\n")
            file.write(clean_text)
            file.write("\n")

        print(f"[GENERATION] Saved {passage_len}-character sample "
              f"({accuracy:.2f}% accurate): {sample_path}")
        print(f"--- SAMPLE PREVIEW (iteration {iteration:,}) ---")
        print("CORRUPTED :", source_text[:SAMPLE_PREVIEW_CHARS].replace("\n", " "))
        print("MODEL     :", output_text[:SAMPLE_PREVIEW_CHARS].replace("\n", " "))
        print("ORIGINAL  :", clean_text[:SAMPLE_PREVIEW_CHARS].replace("\n", " "))
        print("--- END PREVIEW ---")
    except Exception as error:
        print(f"[GENERATION WARNING] Could not generate sample: {error}")


def format_time(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# --------------------------- TRAINING ---------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading '{INPUT_PATH}' and '{OUTPUT_PATH}'...")
    checkpoint = load_latest_checkpoint()
    train_pair, val_pair, vocabulary, stoi, itos = load_data(
        checkpoint["vocabulary"] if checkpoint else None
    )

    n_gpus = torch.cuda.device_count() if DEVICE == "cuda" else 0
    print(f"Device: {DEVICE} ({n_gpus} GPU(s)), mixed precision: {USE_AMP}")
    print(f"Training characters: {len(train_pair[1]):,}")
    print(f"Validation characters: {len(val_pair[1]):,}")
    print(f"Vocabulary size: {len(vocabulary):,}")
    print(f"Model: {N_ENCODER_LAYERS}-encoder / {N_DECODER_LAYERS}-decoder layers, "
          f"{N_EMBED} wide, {N_HEADS} heads")
    print(f"Batch: {BATCH_SIZE} x {BLOCK_SIZE} characters per iteration")
    print(f"Training iterations: {MAX_ITERS:,}")

    core = BART(
        vocab_size=len(vocabulary),
        n_embed=N_EMBED,
        n_heads=N_HEADS,
        n_encoder_layers=N_ENCODER_LAYERS,
        n_decoder_layers=N_DECODER_LAYERS,
        dropout=DROPOUT,
        max_positions=MAX_POSITIONS,
    ).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in core.parameters()):,}")

    optimizer = torch.optim.AdamW(core.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    start_iteration = 0
    best_val_loss = float("inf")
    if checkpoint:
        core.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_iteration = checkpoint["iteration"]
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        restore_rng_state(checkpoint)
        if start_iteration >= MAX_ITERS:
            print(
                f"Checkpoint is already at iteration {start_iteration:,} (MAX_ITERS = {MAX_ITERS:,}). "
                "Increase MAX_ITERS to train further."
            )
            return
        print(f"Continuing from iteration {start_iteration:,} to {MAX_ITERS:,}.")

    # Use every GPU: the batch is split across them automatically.
    model = core
    if n_gpus > 1:
        model = nn.DataParallel(core)
        print(f"Using {n_gpus} GPUs with DataParallel.")

    print("Starting training...\n")
    start_time = time.time()
    last_metrics = None
    iteration = start_iteration

    try:
        for iteration in range(start_iteration + 1, MAX_ITERS + 1):
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = get_lr(iteration)

            source, decoder_input, target = get_batch(train_pair)

            with amp_context():
                logits = model(source, decoder_input)
            logits = logits.float()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            should_evaluate = (
                iteration == start_iteration + 1
                or iteration % EVAL_INTERVAL == 0
                or iteration == MAX_ITERS
            )

            if should_evaluate:
                last_metrics = estimate_metrics(model, train_pair, val_pair)
                elapsed = time.time() - start_time
                iterations_done = iteration - start_iteration
                seconds_per_iteration = elapsed / iterations_done
                remaining = (MAX_ITERS - iteration) * seconds_per_iteration

                train_m = last_metrics["train"]
                val_m = last_metrics["val"]
                best_val_loss = min(best_val_loss, val_m["loss"])

                print(
                    f"\nIteration {iteration:,}/{MAX_ITERS:,} "
                    f"({100 * iteration / MAX_ITERS:.1f}%) | "
                    f"LR {get_lr(iteration):.2e}"
                )
                print(
                    f"Train loss: {train_m['loss']:.4f} | "
                    f"Val loss: {val_m['loss']:.4f} | "
                    f"Val perplexity: {val_m['perplexity']:.2f}"
                )
                print(
                    f"Val accuracy: {val_m['accuracy']:.2f}% | "
                    f"Val error rate: {val_m['error_rate']:.2f}%"
                )
                print(
                    f"Elapsed: {format_time(elapsed)} | "
                    f"Estimated remaining: {format_time(remaining)} | "
                    f"Iterations remaining: {MAX_ITERS - iteration:,}"
                )

            if iteration % SAVE_INTERVAL == 0 or iteration == MAX_ITERS:
                save_checkpoint(core, optimizer, iteration, best_val_loss, vocabulary)
                generate_progress_sample(core, val_pair, itos, iteration)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current progress...")
        save_checkpoint(core, optimizer, iteration, best_val_loss, vocabulary)
        generate_progress_sample(core, val_pair, itos, iteration)

    total_time = time.time() - start_time
    print(f"\nTraining session ended after {format_time(total_time)}.")
    print(f"Checkpoints: {CHECKPOINT_DIR.resolve()}")
    print(f"Generated samples: {SAMPLES_DIR.resolve()}")


if __name__ == "__main__":
    main()