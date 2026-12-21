"""Browser-level regression checks for the official MIS dashboard."""
from pathlib import Path
import time
import urllib.request

from playwright.sync_api import sync_playwright, expect

URL = "http://127.0.0.1:8501"
OUTPUT = Path("layout-checks")
ROUTES = {
    "overview": "87.64%",
    "dataset": "Acquisition and annotation",
    "processing": "Component span selection",
    "segmentation": "88.89%",
    "analytics": "Feature Ablation Study",
    "benchmark": "Measure selected frame",
}


def wait_for_server():
    """Wait for Streamlit to respond before running browser checks."""
    for _ in range(60):
        try:
            urllib.request.urlopen(URL + "/_stcore/health", timeout=2).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start")


def verify_overview(page):
    """Check the overview cards and plotted series against recorded frame results."""
    cards = page.locator(".mis-kpi-4 .mis-kpi")
    expect(cards).to_have_count(4)
    assert cards.locator(".mis-kpi-value").all_text_contents() == [
        "50.07%", "87.64%", "78.14%", "+37.57 pts"]
    assert cards.locator(".mis-kpi-value.mis-gain-positive").evaluate(
        "(el) => getComputedStyle(el).color") == "rgb(22, 128, 60)"
    plot = page.locator(".js-plotly-plot").first
    plot.wait_for(timeout=60000)
    payload = plot.evaluate("""el => ({
        names: el.data.map(t => t.name),
        colors: el.data.map(t => t.line.color),
        xs: el.data.map(t => Array.from(t.x)),
        ys: el.data.map(t => Array.from(t.y)),
        ticks: el.layout.xaxis.tickvals,
        yTicks: el.layout.yaxis.tickvals,
        xTitle: el.layout.xaxis.title.text,
        yTitle: el.layout.yaxis.title.text,
        legend: el.layout.legend.orientation
    })""")
    frames = list(range(211, 292, 10))
    assert payload["names"] == ["Classical Approach", "ML-based Approach"]
    assert payload["colors"] == ["#C2410C", "#005FCC"]
    assert payload["xs"] == [frames, frames]
    assert payload["ticks"] == frames
    assert payload["yTicks"] == [0, .2, .4, .6, .8, 1]
    assert payload["xTitle"] == "Frame" and payload["yTitle"] == "Dice"
    assert payload["legend"] == "h"
    assert round(sum(payload["ys"][0]) / 9 * 100, 2) == 50.07
    assert round(sum(payload["ys"][1]) / 9 * 100, 2) == 87.64
    expect(page.get_by_role("button", name="Compare individual frames →")).to_be_visible()


def verify_segmentation(page, width):
    """Check the segmentation view at the requested viewport width."""
    images = page.locator(".mis2-seg-grid img")
    expect(images).to_have_count(4)
    for img in images.all():
        img.evaluate("(img) => img.decode()")
        assert img.evaluate("(img) => img.naturalWidth") == 512
        assert img.evaluate("(img) => img.naturalHeight") == 512
        assert img.evaluate("(img) => getComputedStyle(img).objectFit") == "contain"
    if width == 1365:
        boxes = [img.bounding_box() for img in images.all()]
        assert abs(boxes[0]["y"] - boxes[1]["y"]) < 2
        assert abs(boxes[2]["y"] - boxes[3]["y"]) < 2
        assert abs(boxes[0]["x"] - boxes[2]["x"]) < 2
        assert abs(boxes[1]["x"] - boxes[3]["x"]) < 2
        assert page.locator(".mis-kpi-value").all_text_contents() == [
            "46.73%", "88.89%", "+42.17 pts"]
        expect(page.get_by_role("button", name="Download mask (PNG)")).to_have_count(1)


def verify_pair(page, route, width):
    """Verify that paired plots align on the selected dashboard route."""
    key = "mis2_analytics_pair" if route == "analytics" else "mis2_processing_pair"
    plots = page.locator(f".st-key-{key} .js-plotly-plot")
    expect(plots).to_have_count(2)
    heights = [plot.evaluate("(el) => el.layout.height") for plot in plots.all()]
    assert heights == [460, 460], heights
    for plot in plots.all():
        assert plot.evaluate("(el) => el.layout.xaxis.tickangle") == 0
    pair = page.locator(f".st-key-{key}")
    columns = pair.locator('[data-testid="stColumn"]')
    expect(columns).to_have_count(2)
    # Assert the real card rectangles, not just Plotly's configured height.
    if width in (1280, 1365):
        boxes = [column.bounding_box() for column in columns.all()]
        assert abs(boxes[0]["y"] - boxes[1]["y"]) <= 2, (route, width, boxes)
        assert abs(boxes[0]["height"] - boxes[1]["height"]) <= 2, (route, width, boxes)
        assert boxes[1]["x"] >= boxes[0]["x"] + boxes[0]["width"], (route, width, boxes)
        plot_boxes = [plot.bounding_box() for plot in plots.all()]
        assert abs(plot_boxes[0]["height"] - plot_boxes[1]["height"]) <= 2, (route, width, plot_boxes)
    if width == 390:
        boxes = [column.bounding_box() for column in columns.all()]
        assert boxes[1]["y"] >= boxes[0]["y"] + boxes[0]["height"] - 2, (route, boxes)


def main():
    """Check the running dashboard at desktop, tablet and phone widths."""
    wait_for_server()
    OUTPUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width, height in [(1365, 900), (1280, 900), (768, 1024), (390, 844)]:
            # Fresh context ensures the default selected frame is reproducible.
            for route, expected in ROUTES.items():
                page = browser.new_page(viewport={"width": width, "height": height},
                                        device_scale_factor=1)
                page.goto(URL + "/?view=" + route, wait_until="domcontentloaded")
                page.get_by_text(expected, exact=True).first.wait_for(timeout=60000)
                expect(page.get_by_test_id("stException")).to_have_count(0)
                if route == "overview":
                    verify_overview(page)
                if route == "segmentation":
                    verify_segmentation(page, width)
                if route in ("analytics", "processing"):
                    verify_pair(page, route, width)
                page.screenshot(path=str(OUTPUT / f"{route}-{width}.png"),
                                full_page=True, animations="disabled")
                print(f"PASS {route}: {width}x{height}")
                page.close()
        page = browser.new_page(viewport={"width": 1365, "height": 900})
        page.goto(URL + "/?view=overview&demo=1", wait_until="domcontentloaded")
        video = page.locator("video").first
        video.wait_for(timeout=60000)
        assert not video.evaluate("(el) => el.loop")
        assert not video.evaluate("(el) => el.autoplay")
        assert video.evaluate("(el) => el.controls")
        browser.close()


if __name__ == "__main__":
    main()
