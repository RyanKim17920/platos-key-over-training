"""Stitch the three v3 videos into full_story.mp4 with a dip to white between clips
(~0.3 s fade out, ~0.3 s fade in, smoothstep). One decoded frame in memory at a time."""
import av, numpy as np
FPS, D = 30, 9                         # 9 frames = 0.3 s each way
# keep-until (s): ~1 s after each figure finishes; the last clip keeps its full hold
CLIPS = [("post1_hero.mp4", 0.0, 10.4 + 12.9 + 0.6 + 1.0),   # hero: figure finished at ~23.9 s; keep ~1 s hold
         ("post2_oneway.mp4", 0.0, 8.7 + 1.0),              # last bar lands at ~8.7 s
         ("post3_maps.mp4", 0.0, None)]                     # last clip keeps its full hold
sm = lambda w: w * w * (3 - 2 * w)

def nframes(path, start_s, keep_s):
    c = av.open(path); n = c.streams.video[0].frames; c.close()
    return (n if keep_s is None else min(n, int(round(keep_s * FPS)))) - int(round(start_s * FPS))

out = av.open("full_story.mp4", "w", options={"movflags": "+faststart"})
st = out.add_stream("libx264", rate=FPS); st.width, st.height, st.pix_fmt = 1600, 900, "yuv420p"
st.options = {"crf": "18", "preset": "slow", "tune": "animation"}
total, dips = 0, []
for ci, (path, start, keep) in enumerate(CLIPS):
    N = nframes(path, start, keep); skip = int(round(start * FPS)); first, lastc = ci == 0, ci == len(CLIPS) - 1
    if not first: dips.append(total)
    c = av.open(path)
    for i, f in enumerate(c.decode(video=0)):
        i -= skip
        if i < 0: continue
        if i >= N: break
        a = f.to_ndarray(format="rgb24").astype(np.float32)
        w = 0.0                                                      # white weight
        if not first and i < D: w = 1 - sm((i + 1) / (D + 1))       # fade in from white
        if not lastc and i >= N - D: w = max(w, sm((i - (N - D) + 1) / (D + 1)))   # fade out to white
        if w > 0: a = a * (1 - w) + 255.0 * w
        for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(a.round().astype(np.uint8)), format="rgb24")): out.mux(p)
        total += 1
    c.close()
for p in st.encode(): out.mux(p)
out.close()
print("frames", total, "seconds", round(total / FPS, 3), "clip boundaries (s):", [round(d / FPS, 2) for d in dips])
