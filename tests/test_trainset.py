"""Offline metadata regression tests; no audio decoder or research dataset needed."""
import importlib.util
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/python/tools/make_trainset.py"


class TrainsetTests(unittest.TestCase):
    def test_scanner_only_lists_files_and_round_trips_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "dataset"
            label = data / "home"
            label.mkdir(parents=True)
            (label / "test silence.wav").touch()
            (label / "directory.wav").mkdir()
            (label / "ignored.txt").touch()
            output = Path(tmp) / "TrainSet.txt"
            subprocess.run([sys.executable, str(SCRIPT), "--dataset_dir", str(data),
                            "--out", str(output)], check=True)
            self.assertEqual(output.read_text(), "home/test silence.wav home\n")
            spec = importlib.util.spec_from_file_location("ears_audio_metadata",
                        ROOT / "src/python/utils/audio.py")
            audio = importlib.util.module_from_spec(spec)
            # Metadata parsing never invokes the audio or numerical libraries.
            with patch.dict(sys.modules, {"librosa": types.ModuleType("librosa"),
                                          "numpy": types.ModuleType("numpy")}):
                spec.loader.exec_module(audio)
            self.assertEqual(audio.load_list(output),
                             [("home/test silence.wav", "home")])

    def test_invalid_label_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "dataset"
            label = data / "bad label"
            label.mkdir(parents=True)
            (label / "fixture.wav").touch()
            output = Path(tmp) / "TrainSet.txt"
            output.write_text("existing\n")
            result = subprocess.run([sys.executable, str(SCRIPT), "--dataset_dir",
                                     str(data), "--out", str(output)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), "existing\n")


if __name__ == '__main__':
    unittest.main()
