#!/usr/bin/env python3
"""
multivarious 3D logo
  rvs : joint density of (X,Y), a mixture of two correlated Gaussians with unequal variances, seen as an "M"
  opt : Nelder-Mead simplexes climbing to the higher peak (computed on this surface)
  fit : optionally, the "M" as a curve fit: data, fitted line, and a confidence band (gp_band)
  ode : a trajectory constrained to stay on the surface, spiralling around the left-hand peak
  dsp : a sine sweep (chirp) in the sky behind the peaks
requires: numpy, fonttools, the rsvg-convert and convert (ImageMagick) commands, pypdf, and the Poppins Bold font
"""
import subprocess
import os
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

#FONT = '/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
FONT = os.path.expanduser('~/.local/share/fonts/Poppins-Bold.ttf')
NAVY, WHITE, GRID = '#0E2240', '#FFFFFF', '#3E7CA6'
MLINE, RED = '#5CE6F5', '#FF1A1A'               # M outline or band, simplexes
FITLINE = '#D100B8'                            # fitted curve
ODE = '#ECEC13' # '#3DFF4E'                                # constrained trajectory
BANDS  = ['#173760', '#2A9D9A', '#D6456B', '#F47C48', '#FFC145', '#FFF4DC']  # low to high
LEVELS = [-1, 0.07, 0.27, 0.48, 0.69, 0.88, 9]

PEAKS = ((-0.80, 0.46, 0.67), (0.80, 0.42, 0.62))   # mean of X, std devs of X and Y
RHO = 0.22                                     # correlation
NSHOW = 10                                     # number of simplexes drawn
SIMPLEX = [(1.28, -1.33), (1.64, -1.10), (1.26, -0.90)]   # initial simplex
Y0, Y1, XM = -2.0, 2.2, 3.4                    # front, back, half-width of the surface

# graded coloring: (elevation, color); violet keeps the teal-to-magenta blend from turning gray
STOPS = [(0.006, '#173760'), (0.12, '#2A9D9A'), (0.27, '#6B5BA8'), (0.42, '#D6456B'),
         (0.62, '#F47C48'), (0.82, '#FFC145'), (1.00, '#FFF4DC')]
NGRADE = 130                                   # number of elevation steps in the graded version

def graded():
    """finely spaced levels, and a color for each"""
    z = STOPS[0][0]+(0.995-STOPS[0][0])*np.linspace(0, 1, NGRADE)**1.9   # finer near the floor
    rgb = np.array([[int(c[i:i+2], 16) for i in (1, 3, 5)] for _, c in STOPS])
    C = np.array([np.interp(z, [e for e, _ in STOPS], rgb[:, i]) for i in range(3)]).T
    return z, ['#%02X%02X%02X' % tuple(int(round(v)) for v in c) for c in C]

def pdf(x, y):
    """equally-weighted mixture, scaled so that the narrower Gaussian alone has height 1"""
    f, a = 0, min(sx*sy for _, sx, sy in PEAKS)
    for m, sx, sy in PEAKS:
        u, v = (x-m)/sx, y/sy
        f = f + a/(sx*sy)*np.exp(-(u*u - 2*RHO*u*v + v*v)/(2*(1-RHO**2)))
    return f

class View:
    """oblique projection, looking along +y and down"""
    def __init__(s, cx, cy, sc, tall, tilt=0.30, shear=0.10):
        s.cx, s.cy, s.sc, s.tall, s.tilt, s.shear = cx, cy, sc, tall, tilt, shear
    def __call__(s, x, y):
        return s.cx+s.sc*(x+s.shear*y), s.cy-s.sc*s.tilt*y-s.tall*pdf(x, y)
    def seen(s, x, y, tol=1.5):
        """True where a surface point is not hidden by surface in front of it"""
        x, y = np.atleast_1d(x)[:, None], np.atleast_1d(y)[:, None]
        yy = y + (Y0-y)*np.linspace(0, 1, 400)[None, :]      # march toward the viewer
        xx = x + s.shear*(y-yy)                              # same screen X
        return s(xx, yy)[1].min(axis=1) > s(x, y)[1][:, 0]-tol

def path(X, Y, close=False):
    return 'M'+' '.join(f'{a:.1f} {b:.1f}' for a, b in zip(X, Y))+('Z' if close else '')

# the "M" as a Gaussian process fit; lengths are in drawing units, positions are fractions of its width
EXACT  = [0.115, 0.43, 0.595, 0.89]             # noise-free data: the band closes to zero here
NNOISY, NOISE, GP_SD, GP_LEN, SEED = 38, 42, 48, 80, 5

def gp_band(X, Xd, sd):
    """posterior standard deviation at X of a Gaussian process with data at Xd, noise std devs sd"""
    K = lambda a, b: GP_SD**2*np.exp(-(a[:, None]-b[None, :])**2/(2*GP_LEN**2))
    Ks = K(X, Xd)
    v = GP_SD**2 - np.sum(Ks*np.linalg.solve(K(Xd, Xd)+np.diag(sd**2+1e-6), Ks.T).T, axis=1)
    return np.sqrt(np.maximum(v, 0))

def fit_M(X, Y, size=1):
    """confidence band (measured vertically), fitted line, and data points; size scales line and points"""
    rng, L = np.random.default_rng(SEED), X[-1]-X[0]
    t = np.linspace(0.07, 0.93, NNOISY)+rng.uniform(-0.012, 0.012, NNOISY)
    Xe, Xn = X[0]+L*np.array(EXACT), X[0]+L*t
    s = gp_band(X, np.r_[Xe, Xn], np.r_[0*Xe, 0*Xn+NOISE])
    h = 1.96*s                                               # 95 percent
    Yn = np.interp(Xn, X, Y)+NOISE*rng.normal(size=NNOISY)
    out  = f'<path d="{path(np.r_[X, X[::-1]], np.r_[Y-h, (Y+h)[::-1]], True)}" fill="{MLINE}"/>\n'
    out += stroke(path(X[::2], Y[::2]), FITLINE, 8*size)
    for a, b in [*zip(Xe, np.interp(Xe, X, Y)), *zip(Xn, Yn)]:
        out += f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{5.5*size:.2f}" fill="{WHITE}"/>\n'
    return out

def surface(view, outline, grade=False, fit=False):
    """
    Paint the region above each elevation level, low to high.  Looking downward, a hidden
    point is always lower than whatever hides it, so this order gives exact visibility.
    """
    ytop, ybot = view(0, Y1)[1], view(0, Y0)[1]
    out = f'<rect x="0" y="{ytop:.1f}" width="1000" height="{ybot-ytop:.1f}" fill="{BANDS[0]}"/>\n'
    y = np.linspace(Y0, Y1, 10000)[None, :]
    X = np.linspace(-3, 3, 1001)[:, None]                    # columns of constant screen X
    x = X - view.shear*y
    Z, S = pdf(x, y), view(x, y)[1]
    Xs = view.cx+view.sc*X[:, 0]
    h = 3 if grade else 1                                    # thin the points: smaller file
    for lev, col in zip(*(graded() if grade else (LEVELS[1:-1], BANDS[1:]))):
        m = Z >= lev
        ok = np.r_[False, m.any(axis=1), False]
        up, dn = np.where(m, S, 1e9).min(axis=1), np.where(m, S, -1e9).max(axis=1)
        d, e = '', np.nonzero(np.diff(ok.astype(int)))[0]
        for i, j in zip(e[::2], e[1::2]):                    # one piece per separate cap
            d += path(np.r_[Xs[i:j:h], Xs[i:j:h][::-1]], np.r_[up[i:j:h], dn[i:j:h][::-1]], True)
        out += f'<path d="{d}" fill="{col}"/>\n'
    peak = Z.max(axis=1)                                     # the "M": skyline of the ridge
    top = np.where(Z >= 0.6*peak[:, None], S, 1e9).min(axis=1); k = peak > 0.045
    if fit: return out, fit_M(Xs[k], top[k], float(fit))
    return out, stroke(path(Xs[k][::2], top[k][::2]), MLINE, outline)

def runs(X, Y, keep):
    """path data for the runs of a curve where keep is True"""
    d, i, n = '', 0, len(X)
    while i < n:
        if keep[i]:
            j = i
            while j+1 < n and keep[j+1]: j += 1
            if j-i > 1: d += path(X[i:j+1], Y[i:j+1])
            i = j
        i += 1
    return d

def stroke(d, col, w):
    return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>\n' if d else ''

def nelder_mead(S, n=30, tol=0.05):
    """maximize pdf; return the simplexes and the step that made each one"""
    S, f = [np.array(p, float) for p in S], lambda p: pdf(*p)
    out = [('start', S)]
    while len(out) < n:
        S = sorted(S, key=f, reverse=True)                   # best, good, worst
        c = (S[0]+S[1])/2; r = 2*c-S[2]
        if f(r) > f(S[0]):
            e = 3*c-2*S[2]
            step, new = ('extension', e) if f(e) > f(r) else ('reflection', r)
        elif f(r) > f(S[1]): step, new = 'reflection', r
        else:
            q = (c+r)/2 if f(r) > f(S[2]) else (c+S[2])/2
            step, new = 'contraction', q
            if f(q) <= max(f(r), f(S[2])): step = 'shrink'
        S = [S[0], (S[0]+S[1])/2, (S[0]+S[2])/2] if step == 'shrink' else [S[0], S[1], new]
        out.append((step, S))
        if max(np.linalg.norm(S[i]-S[i-1]) for i in range(3)) < tol: break
    return out

def text(s, width, cx, base):
    f = TTFont(FONT); gs, cm = f.getGlyphSet(), f.getBestCmap()
    adv = [gs[cm[ord(c)]].width for c in s]; k = width/sum(adv)
    pen = SVGPathPen(gs, ntos=lambda v: f'{v:.1f}'); x = cx-width/2
    for c, a in zip(s, adv):
        gs[cm[ord(c)]].draw(TransformPen(pen, (k, 0, 0, -k, x, base))); x += a*k
    return pen.getCommands()

def svg(word=True, grade=False, mesh_step=0.25, mesh_lw=2.3, fit=False):
    R = 480
    v = View(500, 610, 218, 412) if word else View(500, 725, 250, 545)
    b, M = surface(v, 16 if word else 28, grade, fit)
    if not word: b += M
    if word:                                        # dsp: tapered chirp, behind the surface
        u = np.linspace(0, 1, 1500)
        w = np.sin(2*np.pi*(1.2*u+4.6*u*u))*np.sin(np.pi*u)**0.6
        b = stroke(path((150+700*u)[::2], (215-150*w)[::2]), BANDS[4], 11)+b
    if word:
        t = np.linspace(0, 1, 500)                  # coordinate mesh
        mesh  = [(np.full(500, x), Y0+(Y1-Y0)*t) for x in np.arange(-13, 14)*mesh_step]
        mesh += [(-XM+2*XM*t, np.full(500, y)) for y in np.arange(Y0, Y1, mesh_step)]
        lo = hi = ''
        for x, y in mesh:
            X, Y = v(x, y); s = v.seen(x, y); z = pdf(x, y)
            lo += runs(X, Y, s & (z < LEVELS[1])); hi += runs(X, Y, s & (z >= LEVELS[1]))
        b += stroke(lo, GRID, mesh_lw)+stroke(hi, NAVY, mesh_lw)
        # ode: trajectory on the surface around the left peak
        u = np.linspace(0, 1, 1500); th = np.pi*(1.22+3.0*u); r = 0.72+1.5*u
        (m, sx, sy) = PEAKS[0]; x, y = m+r*sx*np.cos(th), r*sy*np.sin(th)
        d = runs(*v(x, y), v.seen(x, y))
        b += stroke(d, ODE, 7)+M                 # the M covers the ends, where the curve goes behind
        X, Y = v(x, y)
        b += f'<circle cx="{X[0]:.1f}" cy="{Y[0]:.1f}" r="11" fill="{ODE}"/>\n'
        # opt: Nelder-Mead simplexes, stopping once they gather at the peak
        tri, dots = '', ''
        for step, S in nelder_mead(SIMPLEX)[:NSHOW]:
            X, Y = v(*np.array(S).T); tri += path(X, Y, True)
            dots += ''.join(f'<circle cx="{a:.1f}" cy="{c:.1f}" r="HR"/>' for a, c in zip(X, Y))
        b += stroke(tri, RED, 8)+f'<g fill="{RED}">{dots.replace("HR", "8.5")}</g>\n'
        b += f'<rect x="0" y="{v(0, Y0)[1]-2:.1f}" width="1000" height="500" fill="{NAVY}"/>\n'
        b += f'<path d="{text("multivarious", 650, 500, 836)}" fill="{WHITE}"/>\n'
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" role="img" aria-label="multivarious">
<title>multivarious</title>
<defs><clipPath id="c"><circle cx="500" cy="500" r="{R}"/></clipPath></defs>
<circle cx="500" cy="500" r="498" fill="{NAVY}"/>
<g clip-path="url(#c)">
{b}</g>
</svg>'''

def sticker(cut=50.8, bleed=3.175, art=0.94, fit=False):
    """
    print file for a round sticker: sizes in mm (2 inch cut, 1/8 inch bleed), navy runs past the cut by the bleed.
    art < 1 shrinks the artwork inside the cut line to allow for a slightly off-center cut.
    The mesh is coarser and heavier than in the logo, so that it prints cleanly when small.
    """
    page = round(cut+2*bleed, 3); u = 1000/cut; p = page*u          # u: drawing units per mm
    body = svg(True, True, mesh_step=0.4, mesh_lw=4.0, fit=fit)
    body = body[body.index('<defs>'):body.rindex('</svg>')]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{page}mm" height="{page}mm" viewBox="{500-p/2:.2f} {500-p/2:.2f} {p:.2f} {p:.2f}">
<title>multivarious sticker, {cut:g} mm cut, {bleed:g} mm bleed</title>
<rect x="{500-p/2:.2f}" y="{500-p/2:.2f}" width="{p:.2f}" height="{p:.2f}" fill="{NAVY}"/>
<g transform="translate(500 500) scale({art}) translate(-500 -500)">
{body}</g></svg>'''

if __name__ == '__main__':
    for name, w, g in (('multivarious-3d-logo', True, False), ('multivarious-3d-icon', False, False),
                       ('multivarious-3d-logo-graded', True, True), ('multivarious-3d-icon-graded', False, True)):
        open(name+'.svg', 'w').write(svg(w, g))
        subprocess.run(['rsvg-convert', '-w', '2400', name+'.svg', '-o', name+'.png'], check=True)
    name = 'multivarious-3d-logo-fit'                        # the "M" as a curve fit
    open(name+'.svg', 'w').write(svg(True, True, mesh_step=0.4, mesh_lw=4.0, fit=1.3))
    subprocess.run(['rsvg-convert', '-w', '2400', name+'.svg', '-o', name+'.png'], check=True)
    from pypdf import PdfReader, PdfWriter              # record the cut size in the PDF
    from pypdf.generic import RectangleObject
    for name, f in (('multivarious-sticker-2in-print', False), ('multivarious-sticker-2in-fit-print', 1.3)):
        open(name+'.svg', 'w').write(sticker(fit=f))
        subprocess.run(['rsvg-convert', '-f', 'pdf', name+'.svg', '-o', name+'.pdf'], check=True)
        subprocess.run(['rsvg-convert', '-d', '1200', '-p', '1200', name+'.svg', '-o', name+'.png'], check=True)
        subprocess.run(['convert', name+'.png', '-units', 'PixelsPerInch', '-density', '1200', name+'.png'], check=True)
        w = PdfWriter(clone_from=PdfReader(name+'.pdf')); pg = w.pages[0]
        b = 3.175*72/25.4; W, H = float(pg.mediabox.width), float(pg.mediabox.height)
        pg.trimbox = RectangleObject((b, b, W-b, H-b)); w.write(name+'.pdf')
