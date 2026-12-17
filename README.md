# Motion Detection

Detect moving regions in a fixed camera view with Python and OpenCV. The program draws a green box around each region and reports how many frames contained motion. It accepts a webcam or a video file.

## Quick start

Tested on Windows with Python 3.14.6. Run these commands in PowerShell from the project directory. Skip the first line if the virtual environment already exists.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py demo.py
& $py motion.py --video demo.avi
```

Press **Q** or **Esc** to close the preview. The demo generator creates a six-second clip and refuses to replace an existing file.

## Camera and recording

```powershell
& $py motion.py --camera 0
& $py motion.py --video demo.avi --no-preview --output result.avi
```

Recording is optional. Choose a new AVI filename for each run. The output uses MJPEG and contains no audio.

## How it works

The first frame initializes a grayscale background. Each new frame is blurred and compared with that background. A rolling average gives each new frame a 1% weight. Morphological opening removes isolated noise, and dilation joins nearby changes before contour extraction.

| Option | Default | When to change it |
| --- | ---: | --- |
| `--threshold` | 25 | Raise it to ignore small brightness changes. Valid range is 1–255. |
| `--min-area` | 600 | Lower it for small targets. Area is measured in pixels after dilation. |

Start with an empty scene and a stationary camera. Camera shake and sudden lighting changes can trigger false positives. An object that stays still gradually becomes part of the background. Boxes indicate changes in appearance and carry no object identity.

## Tests

```powershell
& $py -m unittest -v
```

The integration test creates a 120-frame video with a moving rectangle in frames 20 through 99 (zero-based). It decodes the annotated output and checks for green marks on each expected frame and nowhere else. This controlled example checks timing and video I/O. It does not measure accuracy on real-world footage.
