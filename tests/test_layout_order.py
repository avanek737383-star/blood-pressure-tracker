import pathlib
import unittest

INDEX = pathlib.Path(__file__).resolve().parents[1] / "static" / "index.html"


class LayoutOrderTests(unittest.TestCase):
    """Dec 23, 2026 mobile reorder (Andrew): picture upload at the top,
    then Review & Confirm, then Last Reading, then the historical graph.
    The DOM itself carries that order at every width, so visual, tab, and
    screen-reader order agree; the History Log follows the graph on
    screen but stays first in the doctor printout."""

    @classmethod
    def setUpClass(cls):
        cls.html = INDEX.read_text(encoding="utf-8")

    def test_section_order(self):
        markers = [
            "<h2>📸 Add New Reading</h2>",
            "<h2>✏️ Review & Confirm</h2>",
            '<div class="stat-title">Last Reading</div>',
            "📈 Readings Trend Over Time",
            "📋 History Log",
        ]
        positions = [self.html.index(m) for m in markers]
        self.assertEqual(positions, sorted(positions))

    def test_upload_review_save_export_hooks_intact(self):
        for hook in (
            'id="add-reading-card"',
            'id="dropzone"',
            'id="file-input"',
            'accept="image/*"',
            'id="review-card"',
            'id="record-form"',
            'id="input-sys"',
            'id="input-dia"',
            'id="input-pulse"',
            'id="input-timestamp"',
            'id="btn-save"',
            'id="stat-latest"',
            'id="trend-svg"',
            'id="records-table-body"',
            "/api/upload",
            "/api/records",
            'id="print-box"',
            "window.print()",
            'id="vram-graph"',
            'id="vram-canvas"',
            "/api/gpu",
            'id="upload-frame"',
            'id="upload-thumb"',
            'id="btn-clear-upload"',
            "clearUploadedImage()",
            'id="upload-done"',
            "Done reading",
        ):
            self.assertIn(hook, self.html)
        # Exactly one upload input and one save form after the move.
        self.assertEqual(self.html.count('id="file-input"'), 1)
        self.assertEqual(self.html.count('id="record-form"'), 1)

    def test_print_box_compact_toolbar_no_export(self):
        # v1.1.6 Aero app-ification (Dec 27, 2026): Print is a narrow
        # toolbar button beside the stretching VRAM graph, not a
        # same-size card; no in-app name header; full-width layout.
        self.assertNotIn("Export CSV", self.html)
        self.assertIn("#print-box { flex:0 0 auto; min-width:128px; height:88px;", self.html)
        self.assertIn("#vram-graph { flex: 1 1 auto; min-width: 0; height: 88px;", self.html)
        self.assertIn('<span class="print-word">Print</span>', self.html)
        self.assertNotIn("<h1", self.html)
        self.assertNotIn("max-width: 1100px", self.html)
        self.assertIn("prefers-color-scheme: dark", self.html)

    def test_print_keeps_history_before_graph(self):
        print_css = self.html.split("@media print", 1)[1]
        self.assertIn(".history-card { order: 1; }", print_css)
        self.assertIn(".trend-card { order: 2; }", print_css)


if __name__ == "__main__":
    unittest.main()

class GpuHistoryPersistenceTests(unittest.TestCase):
    def test_gpu_history_persists_to_disk(self):
        src = (pathlib.Path(__file__).resolve().parents[1] / 'server.py').read_text(encoding='utf-8')
        self.assertIn('gpu-history.json', src)
        self.assertIn('_restore_gpu_history()', src)
        self.assertIn('_persist_gpu_history()', src)
