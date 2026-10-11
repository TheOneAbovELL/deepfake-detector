import os

import pytest
from PIL import Image

from src.dataset import (
    FAKE,
    REAL,
    ImageDataset,
    class_counts,
    generate_demo_dataset,
    list_images,
    scan_dataset,
    stratified_split,
)
from src.preprocessing import build_transform


def _touch_images(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (32, 32), (10, 20, 30)).save(directory / name)


def test_list_images_filters_extensions_case_insensitively(tmp_path):
    _touch_images(tmp_path, ["a.jpg", "b.PNG", "c.JpEg", "d.webp"])
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "sub.jpg").mkdir()               # directories are ignored even with image names
    names = [os.path.basename(p) for p in list_images(tmp_path)]
    assert names == ["a.jpg", "b.PNG", "c.JpEg", "d.webp"]


def test_list_images_missing_dir_returns_empty(tmp_path):
    assert list_images(tmp_path / "nope") == []


def test_scan_dataset_labels(tmp_path):
    _touch_images(tmp_path / "real", ["r1.jpg", "r2.jpg"])
    _touch_images(tmp_path / "fake", ["f1.jpg"])
    samples = scan_dataset(tmp_path / "real", tmp_path / "fake")
    assert class_counts(samples) == {"real": 2, "fake": 1}
    assert all(label == REAL for p, label in samples if "real" in p)
    assert all(label == FAKE for p, label in samples if "fake" in p)


def test_scan_dataset_requires_both_classes(tmp_path):
    _touch_images(tmp_path / "real", ["r1.jpg"])
    with pytest.raises(ValueError, match="Need images in both class folders"):
        scan_dataset(tmp_path / "real", tmp_path / "fake")


def _fake_samples(n_real, n_fake):
    return [(f"r{i}", REAL) for i in range(n_real)] + [(f"f{i}", FAKE) for i in range(n_fake)]


def test_stratified_split_is_disjoint_complete_and_stratified():
    samples = _fake_samples(500, 600)
    train, val, test = stratified_split(samples, 0.1, 0.1, seed=1)
    paths = [p for p, _ in train + val + test]
    assert len(paths) == len(set(paths)) == len(samples)
    assert class_counts(val) == {"real": 50, "fake": 60}
    assert class_counts(test) == {"real": 50, "fake": 60}


def test_stratified_split_is_deterministic_and_seed_dependent():
    samples = _fake_samples(100, 100)
    assert stratified_split(samples, seed=7) == stratified_split(samples, seed=7)
    assert stratified_split(samples, seed=7)[2] != stratified_split(samples, seed=8)[2]


def test_stratified_split_max_per_class():
    train, val, test = stratified_split(_fake_samples(1000, 2000), 0.1, 0.1, max_per_class=100)
    assert class_counts(train + val + test) == {"real": 100, "fake": 100}


@pytest.mark.parametrize("val,test", [(0, 0.1), (0.5, 0.5), (0.1, -0.1)])
def test_stratified_split_rejects_bad_fractions(val, test):
    with pytest.raises(ValueError):
        stratified_split(_fake_samples(10, 10), val, test)


def test_stratified_split_rejects_too_few_images():
    with pytest.raises(ValueError, match="Not enough images"):
        stratified_split(_fake_samples(2, 10))


def test_image_dataset_returns_tensor_and_label(tmp_path):
    _touch_images(tmp_path, ["x.png"])
    ds = ImageDataset([(str(tmp_path / "x.png"), FAKE)], build_transform(64, 32))
    tensor, label = ds[0]
    assert tensor.shape == (3, 64, 64) and label == FAKE


def test_image_dataset_reports_unreadable_file(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="broken.jpg"):
        ImageDataset([(str(bad), REAL)], build_transform(64, 32))[0]


def test_demo_dataset_generation(tmp_path):
    generate_demo_dataset(tmp_path / "real", tmp_path / "fake", n_per_class=6)
    real, fake = list_images(tmp_path / "real"), list_images(tmp_path / "fake")
    assert len(real) == len(fake) == 6
    with Image.open(real[0]) as img:
        assert img.mode == "RGB" and img.size == (64, 64)
    # Second call is a no-op.
    mtime = os.path.getmtime(real[0])
    generate_demo_dataset(tmp_path / "real", tmp_path / "fake", n_per_class=6)
    assert os.path.getmtime(real[0]) == mtime
