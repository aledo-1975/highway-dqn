"""Vista 3D en tercera persona (estilo panel de coche autónomo) del agente entrenado en highway-fast-v0.
Uso: python tesla_view.py --config configs/double_dqn.yaml --model models/X.pt --out video.mp4 --seed 3
Dibuja con PIL a partir del estado real del simulador; el que conduce es nuestra red."""
import argparse, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch, imageio
from hdqn.envs import make_env, flatten_obs
from hdqn.networks import QNetwork, DuelingQNetwork
from hdqn.utils import load_config

SS = 2
W, H = 720 * SS, 960 * SS
HOR = 360 * SS
F = 560 * SS             # focal
CAM_H, CAM_BACK = 4.6, 13.0
LANE_W = 4.0
PALETTE = [(196, 200, 210), (60, 66, 82), (150, 40, 44), (36, 38, 44), (120, 130, 150), (210, 210, 205), (40, 70, 120)]
ACTIONS = ["Cambio al carril izquierdo", "Mantener carril", "Cambio al carril derecho", "Acelerar", "Frenar"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def font(s, b=False): return ImageFont.truetype(FONTB if b else FONT, s)

def proj(x, y, z, cam):
    cx, cy = cam
    dx = x - cx
    if dx < 0.5: return None
    return (W / 2 + F * (y - cy) / dx, HOR + F * (CAM_H - z) / dx)

def background():
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    for v in range(HOR):
        t = v / HOR
        c = tuple(int(a + (b - a) * t) for a, b in zip((196, 204, 226), (236, 226, 232)))
        d.line([(0, v), (W, v)], fill=c)
    for v in range(HOR, H):
        t = (v - HOR) / (H - HOR)
        c = tuple(int(a + (b - a) * t) for a, b in zip((214, 222, 206), (150, 178, 120)))
        d.line([(0, v), (W, v)], fill=c)
    # montañas suaves
    pts = [(0, HOR)] + [(x, HOR - SS * (10 + 8 * np.sin(x / (70 * SS)) + 5 * np.sin(x / (23 * SS)))) for x in range(0, W + 10, 10)] + [(W, HOR)]
    d.polygon(pts, fill=(178, 176, 196))
    return img

def quad(d, pts, fill, outline=None):
    if all(p is not None for p in pts): d.polygon(pts, fill=fill, outline=outline)

def draw_road(d, cam, n_lanes, ego_x, roadx_phase):
    # asfalto y arcenes
    far = 400
    for xs, xe in [(cam[0] + 0.6, cam[0] + far)]:
        L = [proj(xs, -2.5, 0, cam), proj(xe, -2.5, 0, cam), proj(xe, n_lanes * LANE_W + 0.5, 0, cam), proj(xs, n_lanes * LANE_W + 0.5, 0, cam)]
        quad(d, L, (112, 114, 124))
    # líneas continuas de borde
    for y in (-LANE_W / 2 + 0.15, n_lanes * LANE_W - LANE_W / 2 - 0.15):
        quad(d, [proj(cam[0] + 0.6, y - 0.12, 0, cam), proj(cam[0] + far, y - 0.12, 0, cam), proj(cam[0] + far, y + 0.12, 0, cam), proj(cam[0] + 0.6, y + 0.12, 0, cam)], (245, 245, 245))
    # discontinuas
    for k in range(1, n_lanes):
        y = k * LANE_W - LANE_W / 2
        start = np.floor((cam[0]) / 12) * 12
        for s in np.arange(start, cam[0] + 200, 12):
            a, b = max(s, cam[0] + 0.7), s + 4.5
            if b <= a: continue
            quad(d, [proj(a, y - 0.1, 0, cam), proj(b, y - 0.1, 0, cam), proj(b, y + 0.1, 0, cam), proj(a, y + 0.1, 0, cam)], (240, 240, 240))

def shade(c, k): return tuple(max(0, min(255, int(v * k))) for v in c)

def draw_car(d, x, y, cam, body, roof, ego=False, length=4.6, width=1.9, h=1.45):
    x0, x1 = x - length / 2, x + length / 2
    y0, y1 = y - width / 2, y + width / 2
    zb, zw = 0.32, 0.95           # bajos de la carrocería / línea de cintura
    P = lambda a, b, c: proj(a, b, c, cam)
    if P(x0, y0, 0) is None: return
    # sombra difusa
    quad(d, [P(x0 - 0.15, y0 + 0.05, 0), P(x0 - 0.15, y1 - 0.05, 0), P(x1, y1 - 0.05, 0), P(x1, y0 + 0.05, 0)], (84, 86, 94))
    # ruedas (asoman bajo la carrocería)
    for yy in (y0 + 0.05, y1 - 0.38):
        for xx in (x0 + 0.55, x1 - 0.75):
            quad(d, [P(xx, yy, 0), P(xx, yy + 0.33, 0), P(xx, yy + 0.33, 0.5), P(xx, yy, 0.5)], (28, 28, 32))
    side_vis = 1 if y > cam[1] + 0.6 else (-1 if y < cam[1] - 0.6 else 0)
    ys = y0 if side_vis == 1 else y1
    if side_vis:
        quad(d, [P(x0, ys, zb), P(x1, ys, zb), P(x1, ys, zw), P(x0, ys, zw)], shade(body, 0.78))
        quad(d, [P(x0 + 1.25, ys + 0.2 * side_vis, zw), P(x1 - 1.0, ys + 0.2 * side_vis, zw), P(x1 - 1.5, ys + 0.3 * side_vis, h), P(x0 + 1.6, ys + 0.3 * side_vis, h)], shade(roof, 0.9))
    # maletero (tapa superior)
    quad(d, [P(x0, y0 + 0.05, zw), P(x0, y1 - 0.05, zw), P(x0 + 1.25, y1 - 0.2, zw), P(x0 + 1.25, y0 + 0.2, zw)], shade(body, 0.95))
    # techo
    quad(d, [P(x0 + 1.6, y0 + 0.3, h), P(x0 + 1.6, y1 - 0.3, h), P(x1 - 1.5, y1 - 0.3, h), P(x1 - 1.5, y0 + 0.3, h)], shade(body, 0.97))
    # luna trasera inclinada
    quad(d, [P(x0 + 1.25, y0 + 0.2, zw), P(x0 + 1.25, y1 - 0.2, zw), P(x0 + 1.6, y1 - 0.3, h), P(x0 + 1.6, y0 + 0.3, h)], roof)
    quad(d, [P(x0 + 1.3, y0 + 0.35, zw + 0.06), P(x0 + 1.3, y0 + 0.6, zw + 0.06), P(x0 + 1.55, y0 + 0.7, h - 0.06), P(x0 + 1.55, y0 + 0.45, h - 0.06)], shade(roof, 1.6))
    # trasera
    quad(d, [P(x0, y0, zb), P(x0, y1, zb), P(x0, y1, zw), P(x0, y0, zw)], body)
    # paragolpes
    quad(d, [P(x0 - 0.02, y0 + 0.02, zb), P(x0 - 0.02, y1 - 0.02, zb), P(x0 - 0.02, y1 - 0.02, zb + 0.18), P(x0 - 0.02, y0 + 0.02, zb + 0.18)], shade(body, 0.55))
    # pilotos en barra
    quad(d, [P(x0 - 0.02, y0 + 0.08, 0.72), P(x0 - 0.02, y1 - 0.08, 0.72), P(x0 - 0.02, y1 - 0.08, 0.80), P(x0 - 0.02, y0 + 0.08, 0.80)], (150, 30, 36))
    for yy in (y0 + 0.08, y1 - 0.48):
        quad(d, [P(x0 - 0.03, yy, 0.66), P(x0 - 0.03, yy + 0.4, 0.66), P(x0 - 0.03, yy + 0.4, 0.84), P(x0 - 0.03, yy, 0.84)], (232, 48, 52))
    # matrícula
    quad(d, [P(x0 - 0.03, y - 0.26, 0.42), P(x0 - 0.03, y + 0.26, 0.42), P(x0 - 0.03, y + 0.26, 0.55), P(x0 - 0.03, y - 0.26, 0.55)], (240, 240, 236))

def hud(img, speed_kmh, action, n_left, n_right, crashes, lane_txt, step, title):
    w, hh = img.size
    d = ImageDraw.Draw(img, "RGBA")
    d.text((28, 22), "D", font=font(22, True), fill=(60, 60, 70))
    d.text((24, 52), f"{speed_kmh:.0f}", font=font(76), fill=(40, 40, 48))
    d.text((30, 138), "KM/H", font=font(18, True), fill=(60, 60, 70))
    d.text((w - 24, 26), title, font=font(18, True), fill=(60, 60, 70), anchor="ra")
    d.text((w - 24, 52), f"t = {step} s", font=font(16), fill=(90, 90, 100), anchor="ra")
    d.rounded_rectangle([20, hh - 190, w - 20, hh - 140], 14, fill=(255, 255, 255, 215))
    d.text((40, hh - 177), action, font=font(22, True), fill=(30, 30, 40))
    d.rounded_rectangle([20, hh - 130, w - 20, hh - 24], 14, fill=(255, 255, 255, 185))
    d.text((40, hh - 118), lane_txt, font=font(19), fill=(70, 70, 80))
    d.text((40, hh - 90), f"Adelantamientos por la izquierda: {n_left}", font=font(19), fill=(70, 70, 80))
    d.text((40, hh - 62), f"Adelantamientos por la derecha: {n_right}     Choques: {crashes}", font=font(19), fill=(70, 70, 80))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--model", required=True)
    p.add_argument("--out", default="tesla_view.mp4"); p.add_argument("--seed", type=int, default=3)
    p.add_argument("--episodes", type=int, default=1); p.add_argument("--fps", type=int, default=20)
    p.add_argument("--still", default=None, help="guardar también una imagen de este fotograma")
    p.add_argument("--title", default="Agente DQN")
    a = p.parse_args()
    cfg = load_config(a.config)
    env = make_env(cfg["env"])
    Net = DuelingQNetwork if cfg["agent"].get("dueling") else QNetwork
    q = Net(25, 5, cfg["agent"]["hidden"]); q.load_state_dict(torch.load(a.model, map_location="cpu")); q.eval()
    uw = env.unwrapped
    bg = background()
    frames, sub = [], a.fps  # 1 paso de política = 1 s = fps fotogramas
    crashes = 0
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        n_lanes = len(uw.road.network.lanes_list())
        def snap():
            return {id(v): (v.position[0], v.position[1], v.speed) for v in uw.road.vehicles}
        prev = snap(); ego_id = id(uw.vehicle)
        n_left = n_right = 0; step = 0; done = False; action = "Arrancando"
        cam_y = prev[ego_id][1]
        while not done:
            with torch.no_grad():
                act = int(q(torch.as_tensor(flatten_obs(obs)).unsqueeze(0)).argmax())
            action = ACTIONS[act]
            before = {k: v[0] - prev[ego_id][0] for k, v in prev.items() if k != ego_id}
            obs, r, term, trunc, info = env.step(act)
            cur = snap(); step += 1; done = term or trunc
            for k, dx in before.items():
                if k in cur and dx > 0 and cur[k][0] - cur[ego_id][0] < 0:
                    if cur[k][1] > cur[ego_id][1] + 1: n_left += 1   # el otro queda a nuestra derecha: adelantamos por la izquierda
                    elif cur[k][1] < cur[ego_id][1] - 1: n_right += 1
            for i in range(sub):
                t = (i + 1) / sub
                img = bg.copy(); d = ImageDraw.Draw(img)
                ex = prev[ego_id][0] + t * (cur[ego_id][0] - prev[ego_id][0])
                ey = prev[ego_id][1] + t * (cur[ego_id][1] - prev[ego_id][1])
                cam_y += 0.3 * (ey - cam_y)
                cam = (ex - CAM_BACK, cam_y)
                draw_road(d, cam, n_lanes, ex, 0)
                cars = []
                for k in cur:
                    if k == ego_id or k not in prev: continue
                    x = prev[k][0] + t * (cur[k][0] - prev[k][0]); y = prev[k][1] + t * (cur[k][1] - prev[k][1])
                    if 5 < x - cam[0] < 220: cars.append((x, y, k))
                for x, y, k in sorted(cars, key=lambda c: -c[0]):
                    draw_car(d, x, y, cam, PALETTE[k % len(PALETTE)], (40, 44, 52))
                draw_car(d, ex, ey, cam, (246, 246, 248), (25, 25, 30), ego=True)
                v = prev[ego_id][2] + t * (cur[ego_id][2] - prev[ego_id][2])
                lane = int(round(ey / LANE_W)); lane_txt = ["Carril izquierdo", "Carril central", "Carril derecho"][min(max(lane, 0), 2)]
                if term and i == sub - 1: crashes += 1; action = "CHOQUE"
                img = img.resize((W // SS, H // SS), Image.LANCZOS); hud(img, v * 3.6, action, n_left, n_right, crashes, lane_txt, step, a.title)
                frames.append(np.asarray(img))
            prev = cur
    if a.still:
        Image.fromarray(frames[min(len(frames) - 1, int(len(frames) * 0.4))]).save(a.still)
    imageio.mimsave(a.out, frames, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    print(f"{a.out}: {len(frames)} fotogramas, choques={crashes}")

if __name__ == "__main__":
    main()
