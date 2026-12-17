"""PaintBySlidingConcepts: slide a point through a cloud of Qwen's concepts and watch FLUX paint the way.

    python3.13 paint.py             then http://127.0.0.1:8040
    python3.13 paint.py --tiny      random tiny models, to check the plumbing without downloads

A spot is a blend of concept states after block 8 of the Qwen that FLUX.2 klein reads. A road is one straight
line from a start to a stop, each chosen by dragging or by naming words; the pictures are spaced evenly on it. Qwen and FLUX do not fit on a
12 GB card together, so Qwen first reads every spot of a path, then FLUX paints them one by one.
"""
import argparse
import base64
import io
import json
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

import harvest
import painter
import qwen
from space import Space

HERE = os.path.dirname(os.path.abspath(__file__))
MOST_BETWEEN = 60


def fenced_words(fence, out_dir):
    """The WordNet nouns of data/words.json without the blocked ones."""
    with open(os.path.join(HERE, 'data', 'words.json'), encoding='utf-8') as f:
        data = json.load(f)
    keep = [i for i, w in enumerate(data['w']) if not fence.blocked(w)]
    for key in ('w', 'lexi', 'kind'):
        data[key] = [data[key][i] for i in keep]
    data['p'] = np.asarray(data['p']).reshape(-1, 3)[keep].ravel().tolist()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'words_fenced.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return path


def road(ends, between):
    """The blends to paint: the start, `between` even steps, the stop. One picture if there is nowhere to go."""
    a, b = ends[0], ends[-1]
    if a.keys() == b.keys() and all(abs(a[i] - b[i]) < 1e-6 for i in a):
        return [a]
    out = []
    for k in range(between + 2):
        f = k / (between + 1)
        mix = {i: (1 - f) * a.get(i, 0.0) + f * b.get(i, 0.0) for i in set(a) | set(b)}
        out.append({i: w for i, w in mix.items() if w > 1e-6})
    return out


class Studio:
    def __init__(self, lens, picture_filter=None, fence=None, size=512, runs=os.path.join(HERE, 'runs'),
                 words='model', more=0, limit=None, start='forest'):
        self.lens, self.filter, self.fence, self.size = lens, picture_filter, fence or painter.Fence(), size
        self.lm = qwen.Lm(lens.encoder, lens.pipe.tokenizer, lens.device)
        self.lm.read = lens.out_layers[0] - 1          # the block whose output FLUX reads first
        lens.swap.use(lens.encoder)
        print('reading the words (cached after the first run)...', flush=True)
        words_file = fenced_words(self.fence, runs)
        if words == 'model':
            words_file, added = harvest.add_to(words_file, lens.pipe.tokenizer, self.fence, more=more)
            print(f'harvested {added} more words', flush=True)
        self.sp = Space(self.lm, words_file=words_file, limit=limit, cache_dir=runs)
        painter.pca_layout(self.sp)
        self.start = self.sp.index.get(start, 0)
        self.folder = os.path.join(runs, time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(self.folder, exist_ok=True)
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        self.frames, self.count, self.pending = [], 0, 0
        self.roads, self.road = {}, 0       # road number -> its picture files
        self.stops, self.status = 0, 'drag the point, then let go'

    # ------------------------------------------------------------------ what the page asks for
    def cloud(self):
        P = self.sp.P - self.sp.P.mean(0)
        P = P / max(float(np.percentile(np.abs(P), 99)), 1e-9)
        return dict(words=self.sp.words, pos=np.round(P, 4).ravel().tolist(), start=self.start)

    def submit(self, c):
        """A road from the page: path = [start] or [start, stop], each {mix: [[word index, weight], ...]}, plus the
        settings. A new road replaces whatever is still being painted."""
        if not 1 <= len(c['path']) <= 2:
            return dict(ok=False, error='a road has a start and a stop')
        path = []
        for step in c['path']:
            mix = {int(i): float(w) for i, w in step['mix'] if 0 <= int(i) < len(self.sp.words) and float(w) > 0}
            total = sum(mix.values())
            if not mix or not np.isfinite(total):
                return dict(ok=False, error='bad road')
            path.append({i: w / total for i, w in mix.items()})
        job = dict(path=path, between=int(np.clip(int(c.get('between', 6)), 0, MOST_BETWEEN)),
                   words=float(np.clip(float(c.get('words', 1.0)), 0.0, 3.0)),
                   picture=float(np.clip(float(c.get('picture', 1.0)), 0.0, 2.5)),
                   sealed=bool(c.get('sealed', True)), seed=int(c.get('seed', 42)) % 2 ** 31)
        with self.lock:
            self.stops += 1                          # the newest road wins
            self.road += 1
            self.pending += 1
            job['stops'], job['road'] = self.stops, self.road
        self.jobs.put(job)
        return dict(ok=True)

    def stop(self):
        with self.lock:
            self.stops += 1
        return dict(ok=True)

    def reset(self):
        """Start over: nothing more is painted, and the pictures so far leave the session (files stay)."""
        with self.lock:
            self.stops += 1
            self.frames, self.roads = [], {}
        return dict(ok=True)

    def new_frames(self, after):
        with self.lock:
            return dict(items=[f for f in self.frames if f['i'] > after][:6], status=self.status,
                        busy=self.pending > 0)

    # ------------------------------------------------------------------ painting
    def spot(self, mix):
        ix = list(mix)
        w = np.asarray([mix[i] for i in ix], np.float32)
        return (w[:, None] * self.sp.C[ix]).sum(0) / w.sum()

    def label(self, mix):
        top = sorted(mix.items(), key=lambda kv: -kv[1])[:3]
        return ' + '.join(f'{self.sp.words[i]} {w:.0%}' for i, w in top)

    def paint(self, job):
        stopped = lambda: job['stops'] != self.stops
        mixes = road(job['path'], job['between'])
        ready = []
        for n, mix in enumerate(mixes):
            if stopped():
                return
            self.status = f'Qwen reads spot {n + 1} of {len(mixes)}'
            p = self.spot(mix)
            embeds, s, e = painter.spot_embeds(self.lens, self.lm, self.sp.raw(p), sealed=job['sealed'])
            cond = painter.knob_words(self.lens, embeds, s, e, job['words'])
            meaning = [w for w, _, _ in self.sp.nearest(p, 4)]
            ready.append((mix, meaning, tuple(t.cpu() for t in cond)))
        for n, (mix, meaning, cond) in enumerate(ready):
            if stopped():
                return
            self.status = f'FLUX paints {n + 1} of {len(ready)}'
            began = time.time()
            label = self.label(mix)
            img, _ = self.lens.generate(label, target='text' if job['picture'] == 1.0 else 'spatial',
                                        beta=job['picture'], stage='double', size=self.size, seed=job['seed'],
                                        steps=4, prepared=cond)
            if self.filter and not self.filter.ok(img):
                self.status = 'a picture was held back by the filter'
                continue
            self.keep(img, mix, label, meaning, job, time.time() - began)

    def keep(self, img, mix, label, meaning, job, seconds):
        name = f'frame_{self.count:05d}.png'
        img.save(os.path.join(self.folder, name))
        with open(os.path.join(self.folder, 'log.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(file=name, blend={self.sp.words[i]: round(w, 4) for i, w in mix.items()},
                                    nearest=meaning, seed=job['seed'], words=job['words'],
                                    picture=job['picture'], sealed=job['sealed'])) + '\n')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=90)
        with self.lock:
            if job['stops'] != self.stops:           # replaced or reset while it was being painted
                return
            self.roads.setdefault(job['road'], []).append(name)
            self.frames = (self.frames + [dict(
                i=self.count, road=job['road'], label=label, nearest=meaning, mix=[[i, round(w, 5)] for i, w in mix.items()],
                seconds=round(seconds, 1),
                img='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'))])[-400:]
            self.count += 1

    def work_one(self, timeout=None):
        job = self.jobs.get(timeout=timeout)
        try:
            self.paint(job)
            if not self.status.startswith('a picture'):
                self.status = 'drag the point, then let go'
        except Exception as e:                       # say so on the page and stay alive
            import traceback
            traceback.print_exc()
            self.status = f'painting failed: {type(e).__name__}: {e}'
        finally:
            with self.lock:
                self.pending -= 1

    def run(self):
        while True:
            self.work_one()

    def film(self, c):
        """One GIF or one MP4 of the road `road`, or of the whole session when no road is given."""
        kind = c.get('kind')
        if kind not in ('gif', 'mp4'):
            return dict(ok=False, error='gif or mp4')
        with self.lock:
            if c.get('road') is None:
                names = [n for road in sorted(self.roads) for n in self.roads[road]]
                what = 'session'
            else:
                names = list(self.roads.get(int(c['road']), []))
                what = f'road{int(c["road"]):03d}'
        if len(names) < 2:
            return dict(ok=False, error='paint at least two pictures first')
        images = [Image.open(os.path.join(self.folder, n)).convert('RGB') for n in names]
        fps = int(np.clip(int(c.get('fps', 8)), 1, 30))
        name = f'{what}_{time.strftime("%H%M%S")}.{kind}'
        path = os.path.join(self.folder, name)
        if kind == 'gif':
            images[0].save(path, save_all=True, append_images=images[1:], duration=int(round(1000 / fps)), loop=0)
        else:
            try:
                import imageio.v2 as imageio
                with imageio.get_writer(path, fps=fps, codec='libx264', quality=8) as w:
                    for im in images:
                        w.append_data(np.asarray(im))
            except Exception as e:
                return dict(ok=False, error=f'no MP4 ({type(e).__name__}: {e}). pip install imageio imageio-ffmpeg')
        return dict(ok=True, file=name, folder=self.folder, pictures=len(images))


def handler(app, cloud):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype='application/json', code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj):
            self.send(json.dumps(obj).encode())

        def local(self):
            return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

        def do_GET(self):
            url = urlparse(self.path)
            if not self.local():
                return self.send(b'no', 'text/plain', 403)
            if url.path == '/cloud':
                self.send(cloud)
            elif url.path == '/frames':
                self.json(app.new_frames(int(parse_qs(url.query).get('after', ['-1'])[0])))
            elif url.path == '/file':
                name = os.path.basename(parse_qs(url.query).get('name', [''])[0])
                path = os.path.join(app.folder, name)
                if not name.endswith(('.gif', '.mp4')) or not os.path.isfile(path):
                    return self.send(b'', 'text/plain', 404)
                with open(path, 'rb') as f:
                    self.send(f.read(), 'video/mp4' if name.endswith('.mp4') else 'image/gif')
            elif url.path == '/':
                with open(os.path.join(HERE, 'static', 'index.html'), 'rb') as f:
                    self.send(f.read(), 'text/html; charset=utf-8')
            else:
                self.send(b'', 'text/plain', 404)

        def do_POST(self):
            if not self.local() or self.headers.get('Content-Type') != 'application/json':
                return self.send(b'no', 'text/plain', 403)
            path = urlparse(self.path).path
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                if path == '/paint':
                    self.json(app.submit(body))
                elif path == '/stop':
                    self.json(app.stop())
                elif path == '/reset':
                    self.json(app.reset())
                elif path == '/film':
                    self.json(app.film(body))
                else:
                    self.send(b'', 'text/plain', 404)
            except (KeyError, TypeError, ValueError) as e:
                self.json(dict(ok=False, error=f'bad request: {e}'))
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=int, default=512, help='picture size; bigger is slower')
    ap.add_argument('--port', type=int, default=8040)
    ap.add_argument('--more', type=int, default=0, help='also add the N most frequent English words (has names in it)')
    ap.add_argument('--words', choices=('model', 'wordnet'), default='model')
    ap.add_argument('--limit', type=int, help='use only the first N words')
    ap.add_argument('--start', default='forest', help='the word the point starts on')
    ap.add_argument('--no-filter', action='store_true', help='show pictures without the classifier')
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--tiny', action='store_true', help='random tiny models, plumbing only')
    a = ap.parse_args(argv)
    picture_filter = None
    if a.tiny:
        import tiny
        lens, a.size, a.words, a.limit = tiny.lens(), 128, 'wordnet', a.limit or 300
    else:
        import faulthandler
        from flux_knob import KleinLens
        faulthandler.enable()
        if not a.no_filter:
            try:
                picture_filter = painter.PictureFilter()
            except Exception as e:
                raise SystemExit(f'The picture filter could not load ({e}). Fix that, or run with --no-filter.')
        lens = KleinLens()
    app = Studio(lens, picture_filter, size=a.size, words=a.words, more=a.more, limit=a.limit, start=a.start)
    cloud = json.dumps(app.cloud()).encode()
    threading.Thread(target=app.run, daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), handler(app, cloud))
    url = f'http://127.0.0.1:{a.port}'
    print(f'PaintBySlidingConcepts is running at {url}  (Ctrl+C to stop)', flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
