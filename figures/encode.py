"""System python (PyAV). Reads length-prefixed PNGs on stdin, encodes H.264 yuv420p faststart."""
import io, struct, sys
import av, numpy as np
from PIL import Image
out, fps = sys.argv[1], int(sys.argv[2])
WW, HH = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1080, 1350)
c = av.open(out, mode="w", options={"movflags": "+faststart"})
st = c.add_stream("libx264", rate=fps); st.width, st.height, st.pix_fmt = WW, HH, "yuv420p"
st.options = {"crf": "18", "preset": "slow", "tune": "animation"}
inp = sys.stdin.buffer; n = 0
while True:
    h = inp.read(4)
    if len(h) < 4: break
    png = inp.read(struct.unpack(">I", h)[0])
    arr = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    for pk in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")): c.mux(pk)
    n += 1
for pk in st.encode(): c.mux(pk)
c.close(); print("frames", n, file=sys.stderr)
