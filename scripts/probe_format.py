"""Storage format of the evaluated files (camera-ready, decode protocol): codec,
resolution, frame rate and keyframe spacing for a seeded sample of each benchmark,
read from the container with PyAV. Writes camera_tables/s_fmt.tex.
Run: python scripts/probe_format.py   (needs the videos under data/)
"""
import av, glob, os, random, collections, numpy as np
random.seed(0)
SETS = [("NExT-QA / needle", "data/nextqa/NExTVideo/*.mp4"), ("Video-MME", "data/videomme/**/*.mp4"),
        ("MLVU", "data/mlvu_dev/**/*.mp4"), ("EgoSchema", "data/egoschema/**/*.mp4")]
L = [r"\begin{tabular}{lrcccc}", r"\toprule",
     r"benchmark & files & codec & commonest resolution & fps & keyframe gap (frames)\\", r"\midrule"]
for name, pat in SETS:
    files = sorted(glob.glob(pat, recursive=True))
    smp = random.sample(files, min(20, len(files)))
    codecs, res, fps, gaps = collections.Counter(), collections.Counter(), [], []
    for p in smp:
        c = av.open(p); s = c.streams.video[0]
        codecs[s.codec_context.name] += 1; res[(s.codec_context.width, s.codec_context.height)] += 1
        fps.append(float(s.average_rate or 0))
        kf, i = [], 0
        for pkt in c.demux(s):
            if pkt.size == 0: continue
            if pkt.is_keyframe: kf.append(i)
            i += 1
            if i > 4000: break
        if len(kf) > 1: gaps.append(float(np.median(np.diff(kf))))
        c.close()
    w, h = res.most_common(1)[0][0]
    L.append(f"{name} & {len(smp)} & {'/'.join(k.upper().replace('H264','H.264') for k in codecs)} & "
             f"${w}{{\\times}}{h}$ & " + (f"${min(fps):.0f}$" if round(min(fps)) == round(max(fps)) else f"${min(fps):.0f}$--${max(fps):.0f}$") + " & "
             f"${np.median(gaps):.0f}$ (${min(gaps):.0f}$--${max(gaps):.0f}$)\\\\")
    print(name, dict(codecs), res.most_common(2), min(fps), max(fps), np.median(gaps), min(gaps), max(gaps))
L += [r"\bottomrule", r"\end{tabular}"]
_td = os.path.join(os.environ.get("GLANCE_OUT", "outputs"), "camera_tables"); os.makedirs(_td, exist_ok=True)
open(os.path.join(_td, "s_fmt.tex"), "w").write("\n".join(L) + "\n")
