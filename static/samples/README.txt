Drop houseplant photos here (.jpg/.jpeg/.png/.webp).

When the webcam is unavailable, the frontend calls GET /samples and loops over
these images, sending one per tick to /analyze — exactly like live webcam frames.

If this folder is empty, the UI shows a "no samples found" message in the banner.
