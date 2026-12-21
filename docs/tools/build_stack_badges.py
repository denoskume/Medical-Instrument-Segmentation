"""Build standalone SVG badges for the README.

Usage
-----
    python docs/tools/build_stack_badges.py

Workflow
--------
Run from the repository root with network access to Devicon. Validate
each SVG and embed the artwork in docs/images/stack. The resulting
badges require no remote image requests when viewed.
"""
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
BASE = "https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons"
OUTPUT = Path("docs/images/stack")
TECHNOLOGIES = [
    ("python", "Python", 109),
    ("opencv", "OpenCV", 118),
    ("scikitlearn", "Scikit-learn", 139),
    ("pandas", "Pandas", 110),
    ("numpy", "NumPy", 112),
    ("streamlit", "Streamlit", 123),
]


def make_badge(slug, label, width):
    """Embed the original Devicon SVG in a white, bordered badge.

    Parameters
    ----------
    slug : str
        Devicon identifier used in the source URL and output filename.
    label : str
        Technology name used for visible and accessible text.
    width : int
        Badge width in SVG pixels.

    Raises
    ------
    ValueError
        The downloaded icon is missing its SVG root or viewBox.

    Notes
    -----
    The build fetches the logo once and embeds it under docs/images/stack.
    """
    with urlopen(f"{BASE}/{slug}/{slug}-original.svg", timeout=30) as response:
        logo = ET.fromstring(response.read())
    if logo.tag != f"{{{SVG}}}svg" or not logo.get("viewBox"):
        raise ValueError(f"Invalid SVG logo: {slug}")

    badge = ET.Element(f"{{{SVG}}}svg", {
        "width": str(width), "height": "52", "viewBox": f"0 0 {width} 52",
        "role": "img", "aria-label": label,
    })
    ET.SubElement(badge, f"{{{SVG}}}title").text = label
    ET.SubElement(badge, f"{{{SVG}}}rect", {
        "x": "0.5", "y": "0.5", "width": str(width - 1), "height": "51",
        "rx": "7", "fill": "#ffffff", "stroke": "#dedede",
    })
    logo.attrib.update({"x": "12", "y": "14", "width": "24", "height": "24"})
    badge.append(logo)
    ET.SubElement(badge, f"{{{SVG}}}text", {
        "x": "43", "y": "31", "font-family": "Arial, Helvetica, sans-serif",
        "font-size": "15", "font-weight": "600", "fill": "#202124",
    }).text = label
    ET.ElementTree(badge).write(OUTPUT / f"{slug}.svg", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for technology in TECHNOLOGIES:
        make_badge(*technology)
        print(f"Created {OUTPUT / (technology[0] + '.svg')}")
