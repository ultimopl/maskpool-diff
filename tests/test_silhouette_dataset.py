import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from silhouette_net import (
    MicroSilhouettePredictor,
    load_bw_mask16,
    load_manifest_masks,
    load_silhouette_manifest,
    parse_bw_grid16,
    train_predictor,
)


def _make_grid(active_coords):
    grid = [["0"] * 16 for _ in range(16)]
    for r, c in active_coords:
        grid[r][c] = "1"
    return "\n".join("".join(row) for row in grid)


def test_parse_bw_grid16_orientation_and_dilation():
    # Top-left (0, 1) and bottom-right (15, 14) preserve exact row/col orientation
    text = _make_grid([(0, 1), (15, 14)])
    m = parse_bw_grid16(text, dilation=0)
    assert m.shape == (16, 16)
    assert m.dtype == torch.bool
    assert m[0, 1].item() is True
    assert m[1, 0].item() is False
    assert m[15, 14].item() is True
    assert int(m.sum().item()) == 2

    m_dil = parse_bw_grid16(text, dilation=1)
    assert m_dil[0, 0].item() is True
    assert m_dil[1, 2].item() is True
    assert m_dil[14, 15].item() is True


@pytest.mark.parametrize(
    "bad_grid",
    [
        "",
        "0" * 16,  # only 1 row
        "\n".join(["0" * 15] * 16),  # wrong width
        "\n".join(["0" * 16] * 15 + ["0" * 15 + "2"]),  # invalid char
        "```\n" + "\n".join(["0" * 16] * 16) + "\n```",  # markdown fence
    ],
)
def test_parse_bw_grid16_rejects_malformed(bad_grid):
    with pytest.raises(ValueError):
        parse_bw_grid16(bad_grid)


def test_thin_stroke_preserved_in_mask_loader(tmp_path):
    # 1px vertical stroke on 64x64 image must survive downsampling to 16x16
    # and file path vs in-memory PIL.Image must produce identical masks.
    img = Image.new("L", (64, 64), 0)
    for y in range(8, 56):
        img.putpixel((32, y), 255)
    p = tmp_path / "thin.png"
    img.save(p)
    m_path = load_bw_mask16(p, thresh=0.5, dilation=0)
    m_mem = load_bw_mask16(img, thresh=0.5, dilation=0)
    assert m_path.shape == (16, 16)
    assert m_path[2:14, 8].all().item() is True
    assert torch.equal(m_path, m_mem)

    # Rectangular images (8x64 and 64x8) with 1px strokes: path == in-memory
    for size, stroke_fn in [
        ((8, 64), lambda im: [im.putpixel((4, y), 255) for y in range(8, 56)]),
        ((64, 8), lambda im: [im.putpixel((x, 4), 255) for x in range(8, 56)]),
    ]:
        rect = Image.new("L", size, 0)
        stroke_fn(rect)
        rp = tmp_path / f"rect_{size[0]}x{size[1]}.png"
        rect.save(rp)
        mr_path = load_bw_mask16(rp, thresh=0.5, dilation=0)
        mr_mem = load_bw_mask16(rect, thresh=0.5, dilation=0)
        assert mr_path.shape == (16, 16)
        assert mr_path.any().item() is True
        assert torch.equal(mr_path, mr_mem)


@pytest.mark.parametrize("blank_field", ["id", "prompt", "split", "source", "rights"])
def test_manifest_rejects_whitespace_only_required_fields(tmp_path, blank_field):
    grid = _make_grid([(7, 7)])
    rec = {
        "id": "ok-1",
        "prompt": "potion bottle",
        "split": "train",
        "source": "manual",
        "rights": "project-authored",
        "grid": grid,
    }
    rec[blank_field] = "   \t  "
    manifest = tmp_path / f"blank_{blank_field}.jsonl"
    manifest.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=blank_field):
        load_silhouette_manifest(manifest)


def test_manifest_requires_exactly_one_of_mask_or_grid(tmp_path):
    grid = _make_grid([(7, 7)])
    both = {
        "id": "dup-source-1",
        "prompt": "potion bottle",
        "split": "train",
        "source": "manual",
        "rights": "project-authored",
        "mask": "masks/p.png",
        "grid": grid,
    }
    m_both = tmp_path / "both.jsonl"
    m_both.write_text(json.dumps(both) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Line 1 \(id='dup-source-1'\).*exactly one"):
        load_silhouette_manifest(m_both)

    neither = {k: v for k, v in both.items() if k not in ("mask", "grid")}
    neither["id"] = "no-source-2"
    m_neither = tmp_path / "neither.jsonl"
    m_neither.write_text(json.dumps(neither) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Line 1 \(id='no-source-2'\).*exactly one"):
        load_silhouette_manifest(m_neither)

    blank_mask = dict(neither, id="blank-mask-3", mask="   ")
    m_blank = tmp_path / "blank_mask.jsonl"
    m_blank.write_text(json.dumps(blank_mask) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Line 1 \(id='blank-mask-3'\).*mask"):
        load_silhouette_manifest(m_blank)


def test_manifest_detects_prompt_and_group_split_leakage(tmp_path):
    grid = _make_grid([(7, 7), (7, 8), (8, 7), (8, 8)])
    manifest = tmp_path / "leak_prompt.jsonl"
    rows = [
        {"id": "a1", "prompt": "Red Potion Bottle", "grid": grid, "source": "manual", "rights": "project-authored", "split": "train"},
        {"id": "a2", "prompt": "  red   potion bottle ", "grid": grid, "source": "manual", "rights": "project-authored", "split": "val"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Split leakage detected for prompt"):
        load_silhouette_manifest(manifest, check_splits=True)

    manifest_grp = tmp_path / "leak_group.jsonl"
    rows_grp = [
        {"id": "g1", "prompt": "tall sword", "group": "swords", "grid": grid, "source": "manual", "rights": "project-authored", "split": "train"},
        {"id": "g2", "prompt": "golden longsword", "group": "swords", "grid": grid, "source": "manual", "rights": "project-authored", "split": "val"},
    ]
    manifest_grp.write_text("\n".join(json.dumps(r) for r in rows_grp), encoding="utf-8")
    with pytest.raises(ValueError, match="Split leakage detected for group"):
        load_silhouette_manifest(manifest_grp, check_splits=True)


def test_invalid_embedding_dimensions_raise():
    model = MicroSilhouettePredictor(text_dim=8, hidden_dim=16)
    with pytest.raises(ValueError, match="Expected pooled_text shape"):
        model(torch.randn(2, 12))
    with pytest.raises(ValueError, match="Expected pooled_text shape"):
        model(torch.randn(8))

    with pytest.raises(ValueError, match="Expected embeddings shape"):
        train_predictor(torch.randn(8), torch.zeros(1, 16, 16))
    with pytest.raises(ValueError, match="Expected masks16 shape"):
        train_predictor(torch.randn(2, 8), torch.zeros(3, 16, 16))


def test_checkpoint_metadata_roundtrip_and_cli_without_rdflow(tmp_path):
    # Create one PNG mask and one inline ASCII grid in an independent manifest
    img = Image.new("L", (64, 64), 0)
    for y in range(16, 48):
        for x in range(28, 36):
            img.putpixel((x, y), 255)
    mask_rel = "masks/sword.png"
    (tmp_path / "masks").mkdir()
    img.save(tmp_path / mask_rel)

    grid = _make_grid([(r, c) for r in range(6, 10) for c in range(5, 11)])
    manifest = tmp_path / "manifest.jsonl"
    records = [
        {"id": "ex-1", "prompt": "vertical sword", "group": "weapons", "mask": mask_rel, "source": "manual", "rights": "project-authored", "split": "train"},
        {"id": "ex-2", "prompt": "small treasure chest", "group": "props", "grid": grid, "source": "procedural", "rights": "project-authored", "split": "train"},
        {"id": "ex-3", "prompt": "round potion flask", "group": "potions", "grid": grid, "source": "procedural", "rights": "project-authored", "split": "val"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    # Verify manifest + mask loader directly
    train_recs = load_silhouette_manifest(manifest, split="train", check_splits=True)
    assert [r["id"] for r in train_recs] == ["ex-1", "ex-2"]
    masks = load_manifest_masks(train_recs, base_dir=tmp_path, dilation=0)
    assert masks.shape == (2, 16, 16)

    # Save precomputed embeddings dict (no RD-Flow-64 loaded anywhere)
    embs_path = tmp_path / "embs.pt"
    torch.save(
        {
            "ex-1": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "ex-2": torch.tensor([0.0, 1.0, 0.0, 0.0]),
            "ex-3": torch.tensor([0.0, 0.0, 1.0, 0.0]),
        },
        embs_path,
    )
    out_ckpt = tmp_path / "predictor.pt"
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "silhouette_net.py"),
            "--manifest",
            str(manifest),
            "--embeddings",
            str(embs_path),
            "--split",
            "train",
            "--hidden-dim",
            "16",
            "--epochs",
            "40",
            "--seed",
            "7",
            "--encoder-revision",
            "unit-test-enc-v1",
            "--out",
            str(out_ckpt),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved" in res.stdout

    loaded = MicroSilhouettePredictor.load(out_ckpt)
    assert loaded.text_dim == 4
    assert loaded.hidden_dim == 16
    assert loaded.metadata["encoder_revision"] == "unit-test-enc-v1"
    assert loaded.metadata["split"] == "train"
    assert loaded.metadata["seed"] == 7
    assert loaded.metadata["rights"] == ["project-authored"]

    # Confirm removed --distill-rdflow flag is no longer accepted
    bad = subprocess.run(
        [sys.executable, str(repo_root / "silhouette_net.py"), "--distill-rdflow", "/tmp/nope"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
