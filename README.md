# Paint by sliding concepts

A cloud of Qwen's concepts, and a point in it that **you** move. FLUX.2 klein paints the point, and the pictures
in between, so you can watch one thing turn into another and slide back and forth through the change.

No explorer, no eye, no wear: only your hand. It grew out of
[LooseQualia3](https://github.com/anttiluode/LooseQualia3).

```
git clone https://github.com/anttiluode/PaintBySlidingConcepts
cd PaintBySlidingConcepts
python -m pip install -r requirements.txt
python paint.py
```

It opens http://127.0.0.1:8040. Written for a 12 GB NVIDIA card. On Windows install the CUDA build of torch first.
Stop LooseQualia before starting it: both will not fit on the card. The first start reads all the words through
Qwen once.

## Use it

| | |
| --- | --- |
| press, drag, let go | one straight road from where you pressed to where you let go. Press on the point to go on from it |
| click | one picture of that spot |
| from, to | type words; separate several with commas to mix them in equal parts; then Go |
| right-drag or shift-drag, wheel | turn and zoom the cloud |
| images between | how many pictures lie between the start and the stop (0 to 60); both ends are always painted |
| slide through, Play, ◀ ▶ | move back and forth through the road you just painted |
| noise seed | the same spot, another picture; keep it fixed to see only the concept change |
| knob: words, knob: picture | contrast on what FLUX reads, and inside FLUX |
| Reset | start over: clears the pictures, both word boxes and the point (settings stay) |
| Save GIF, Save MP4 | the road you are looking at, or everything since the last Reset; downloads and stays in `runs/` |

It paints after you let go, not while you drag. Qwen reads the spots and FLUX paints them, and on a 12 GB
card they take turns, so each road costs a moment for the change of models before the first picture.

## One road at a time

A road has a start and a stop and nothing else. A new road replaces one that is still being painted, so wait
for a long one to finish before you click again.

The same words with the same **noise seed** paint the same picture again. Change the seed for a new one.

## What the point is

A star is one word: the state Qwen holds for it after block 8. Between stars the point is a blend of the six
nearest on your screen, the nearer the stronger. Turning the cloud changes which stars are near each other on the
screen, so the same drag from another angle is another road.

The 3D cloud is a flattening (the first three principal components) of a space with 2560 directions. Stars that
look close need not be close in Qwen, which is why a short stroke can sometimes change the picture a lot. Under
the picture are the words Qwen itself finds nearest to the spot.

In-betweens are equal steps in the blend from start to stop. All pictures of a road share one noise seed, which is why
the layout tends to stay while the subject changes.

## Guards

`fence.txt` blocks words, and a small classifier holds back sexual pictures. It does not look for violence or
anything else. `--no-filter` turns it off.

## Status and files

`python -m unittest test_paint` checks the wiring on random tiny models. `python paint.py --tiny` does the same
in the browser. **It has not yet been run on the real models.**

`paint.py` is the program and `static/index.html` the page. `painter.py`, `flux_knob.py`, `img_knob.py`,
`qwen.py`, `space.py`, `ring.py`, `harvest.py`, `tiny.py` and `data/words.json` come unchanged from LooseQualia3.
Pictures and `log.jsonl` (the blend of every picture) are saved in `runs/<time>/`.

MIT licence. FLUX.2 klein 4B and Qwen3 are Apache 2.0.
