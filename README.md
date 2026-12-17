# rtx-pro-6000-test

One script to check an NVIDIA RTX PRO 6000 Blackwell (96 GB) before buying it, especially second hand.
It runs on the seller's PC in about 15 minutes and writes a report you can keep.

## Run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs CUDA 12.8+ builds
python gpu_check.py                 # full check, 10 min load test
python gpu_check.py --minutes 20    # longer load test
python gpu_check.py --llm           # also run gpt-oss:120b through Ollama (~65 GB download)
python gpu_check.py --quick         # identity + health counters only, no PyTorch needed
```

The NVIDIA driver must be recent enough for Blackwell (570 or newer). The report goes to `gpu_report.txt`;
the exit code is 0 only if every test passed.

## What it checks

| # | Test | Pass means | Red flags |
|---|------|-----------|-----------|
| 1 | Identity | name contains "RTX PRO 6000", ~97,000+ MiB of memory; shows Max-Q (300 W) vs Workstation (600 W) | wrong name or memory (relabelled card), serial different from the sticker/box |
| 2 | Health counters | no uncorrectable ECC errors, no remapped or pending memory rows | any remapped rows or a pending remap: the memory is failing |
| 3 | VRAM | every GiB filled with 5 patterns (incl. address-in-data) reads back exactly | any wrong word |
| 4 | Bandwidth + PCIe | device copy speed > 1,100 GB/s (spec 1,792) | very low numbers; a slow PCIe number can just be the test PC's slot |
| 5 | Load | full-power bf16 matrix multiplies for N minutes, every result checked; logs temp, power, clocks, fan every 10 s | wrong results, ≥ 90 °C, clocks collapsing mid-run |
| 6 | LLM (optional) | a 120B model loads into VRAM and generates at > 10 tok/s | crashes or very slow output |

A report the seller sends you is only as trustworthy as the seller: run it yourself on the day.

## Trying it on another card

`python gpu_check.py --any-gpu --minutes 1` runs the same tests on whatever NVIDIA card is installed
(size limits relaxed). Tested this way on an RTX 3090.
