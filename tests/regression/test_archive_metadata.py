"""Keep local paths and editing metadata out of the published acquisition."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def test_published_images():
    """Check all 30 filenames and reject descriptive TIFF tags and PNG text."""
    source = Path(__file__).resolve().parents[2] / "data/raw/catheter.zip"
    expected = {
        f"catheter/{pattern.format(number)}"
        for number in range(201, 292, 10)
        for pattern in ("frame_{}.png", "{}_GuideWire.tiff", "{}_MicroCath.tiff")
    }
    # Document name, description, artist, Photoshop, EXIF, GPS, ICC and XMP.
    metadata_tags = {269, 270, 315, 34377, 34665, 34853, 34675, 700}
    with ZipFile(source) as archive:
        assert sorted(archive.namelist()) == sorted(expected)
        assert not archive.comment
        for item in archive.infolist():
            assert not item.comment and not item.extra
            with Image.open(BytesIO(archive.read(item))) as image:
                image.load()
                assert image.size == (512, 512)
                assert metadata_tags.isdisjoint(image.getexif())
                assert not getattr(image, "text", {})
