"""
Visual Effects Library
=======================
Shared particle systems, trail renderers, glow effects, and color palettes
for all Kinect V2 Dance projects.
"""

import math
import random
import numpy as np
import cv2


# ============================================================================
# Color Palettes
# ============================================================================

PALETTES = {
    "neon": [
        (255, 0, 102),   # hot pink
        (0, 255, 204),   # cyan
        (255, 255, 0),   # yellow
        (153, 0, 255),   # purple
        (0, 153, 255),   # blue
        (255, 102, 0),   # orange
    ],
    "fire": [
        (0, 0, 255),     # red (BGR)
        (0, 69, 255),    # orange-red
        (0, 165, 255),   # orange
        (0, 255, 255),   # yellow
        (128, 255, 255), # light yellow
    ],
    "ice": [
        (255, 200, 150), # light blue
        (255, 150, 50),  # blue
        (200, 100, 0),   # dark blue
        (255, 255, 200), # pale cyan
        (255, 220, 180), # ice
    ],
    "pizza": [
        (30, 105, 210),  # tomato red (BGR)
        (55, 175, 230),  # cheese gold
        (60, 180, 75),   # basil green
        (0, 70, 140),    # crust brown
        (80, 220, 255),  # flour white-gold
    ],
    "aurora": [
        (0, 255, 128),   # green
        (128, 255, 0),   # teal
        (255, 128, 0),   # blue
        (255, 0, 128),   # purple
        (128, 0, 255),   # magenta
        (0, 128, 255),   # orange
    ],
    "midnight": [
        (80, 0, 20),     # deep navy
        (120, 0, 60),    # dark purple
        (60, 0, 100),    # deep magenta
        (200, 50, 100),  # electric blue
        (255, 100, 150), # bright cyan
    ],
}


def get_palette(name="neon"):
    """Get a color palette by name."""
    return PALETTES.get(name, PALETTES["neon"])


def cycle_color(palette, t, speed=1.0):
    """Smoothly cycle through a palette over time t."""
    n = len(palette)
    idx = (t * speed) % n
    i = int(idx)
    frac = idx - i
    c1 = palette[i % n]
    c2 = palette[(i + 1) % n]
    return tuple(int(c1[j] + (c2[j] - c1[j]) * frac) for j in range(3))


def random_palette_color(palette_name="neon"):
    """Pick a random color from a palette."""
    pal = get_palette(palette_name)
    return random.choice(pal)


# ============================================================================
# Particle System
# ============================================================================

class Particle:
    """A single particle with position, velocity, color, and lifetime."""

    __slots__ = ['x', 'y', 'vx', 'vy', 'color', 'size', 'life', 'max_life',
                 'gravity', 'friction', 'style']

    def __init__(self, x, y, vx=0, vy=0, color=(255, 255, 255), size=4,
                 life=1.0, gravity=0.15, friction=0.98, style="circle"):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.color = color
        self.size = size
        self.life = life
        self.max_life = life
        self.gravity = gravity
        self.friction = friction
        self.style = style

    @property
    def alive(self):
        return self.life > 0

    @property
    def alpha(self):
        return max(0, self.life / self.max_life)

    def update(self, dt=1.0):
        """Update particle physics."""
        self.vy += self.gravity * dt
        self.vx *= self.friction
        self.vy *= self.friction
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt * 0.016  # ~60fps


class ParticleSystem:
    """
    Manages a collection of particles with various emission patterns.

    Usage:
        ps = ParticleSystem(max_particles=500)
        ps.emit_burst(x, y, count=30, speed=5)
        ps.update()
        ps.draw(frame)
    """

    def __init__(self, max_particles=1000, palette="neon"):
        self.particles = []
        self.max_particles = max_particles
        self.palette = palette

    def emit(self, x, y, vx=0, vy=0, count=1, spread=2.0, speed=3.0,
             size=4, life=1.5, gravity=0.15, style="circle"):
        """Emit particles at a position."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = random.uniform(0, 2 * math.pi)
            spd = random.uniform(0.5, speed)
            p = Particle(
                x=x + random.uniform(-spread, spread),
                y=y + random.uniform(-spread, spread),
                vx=vx + math.cos(angle) * spd,
                vy=vy + math.sin(angle) * spd,
                color=random_palette_color(self.palette),
                size=random.uniform(size * 0.5, size * 1.5),
                life=random.uniform(life * 0.6, life),
                gravity=gravity,
                style=style,
            )
            self.particles.append(p)

    def emit_burst(self, x, y, count=30, speed=6.0, size=5, life=2.0,
                   gravity=0.1, style="circle"):
        """Emit a radial burst of particles."""
        self.emit(x, y, count=count, speed=speed, size=size, life=life,
                  gravity=gravity, style=style)

    def emit_fountain(self, x, y, count=10, speed=8.0, size=4, life=2.5):
        """Emit particles upward like a fountain (for pizza tossing)."""
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = random.uniform(-0.6, 0.6) - math.pi / 2  # upward
            spd = random.uniform(speed * 0.5, speed)
            p = Particle(
                x=x + random.uniform(-5, 5),
                y=y,
                vx=math.cos(angle) * spd,
                vy=math.sin(angle) * spd,
                color=random_palette_color(self.palette),
                size=random.uniform(size * 0.5, size * 1.5),
                life=random.uniform(life * 0.7, life),
                gravity=0.2,
                style="circle",
            )
            self.particles.append(p)

    def emit_spiral(self, x, y, count=20, radius=30, speed=3.0, life=2.0):
        """Emit particles in a spiral pattern (for dough spinning)."""
        for i in range(count):
            if len(self.particles) >= self.max_particles:
                break
            angle = (i / count) * 2 * math.pi
            px = x + math.cos(angle) * radius
            py = y + math.sin(angle) * radius
            p = Particle(
                x=px, y=py,
                vx=math.cos(angle + math.pi / 2) * speed,
                vy=math.sin(angle + math.pi / 2) * speed,
                color=random_palette_color(self.palette),
                size=random.uniform(2, 5),
                life=random.uniform(life * 0.7, life),
                gravity=0.02,
                friction=0.99,
                style="circle",
            )
            self.particles.append(p)

    def update(self, dt=1.0):
        """Update all particles and remove dead ones."""
        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.alive]

    def draw(self, frame):
        """Draw all particles onto a frame."""
        for p in self.particles:
            if not p.alive:
                continue

            alpha = p.alpha
            color = tuple(int(c * alpha) for c in p.color)
            size = max(1, int(p.size * alpha))
            ix, iy = int(p.x), int(p.y)

            if p.style == "circle":
                cv2.circle(frame, (ix, iy), size, color, -1)
            elif p.style == "spark":
                end_x = ix + int(p.vx * 3)
                end_y = iy + int(p.vy * 3)
                cv2.line(frame, (ix, iy), (end_x, end_y), color, max(1, size // 2))
            elif p.style == "square":
                cv2.rectangle(frame, (ix - size, iy - size),
                              (ix + size, iy + size), color, -1)

        return frame

    @property
    def count(self):
        return len(self.particles)


# ============================================================================
# Trail Renderer
# ============================================================================

class TrailRenderer:
    """
    Draws fading motion trails for tracked points.

    Usage:
        trail = TrailRenderer(max_length=60)
        trail.add_point("left_hand", (x, y), color)
        trail.draw(frame)
    """

    def __init__(self, max_length=60, fade=True, thickness_range=(2, 10)):
        self.trails = {}  # name -> list of (x, y, color, timestamp)
        self.max_length = max_length
        self.fade = fade
        self.min_thickness, self.max_thickness = thickness_range

    def add_point(self, name, pos, color=(0, 255, 200), speed=0.0):
        """Add a point to a named trail."""
        if pos is None:
            return
        if name not in self.trails:
            self.trails[name] = []
        thickness = min(self.max_thickness, max(self.min_thickness,
                                                 int(self.min_thickness + speed * 5)))
        self.trails[name].append((pos[0], pos[1], color, thickness))
        if len(self.trails[name]) > self.max_length:
            self.trails[name].pop(0)

    def draw(self, frame):
        """Draw all trails onto a frame."""
        for name, points in self.trails.items():
            n = len(points)
            if n < 2:
                continue

            for i in range(1, n):
                alpha = i / n if self.fade else 1.0
                x1, y1, color1, t1 = points[i - 1]
                x2, y2, color2, t2 = points[i]

                color = tuple(int(c * alpha) for c in color2)
                thickness = max(1, int(t2 * alpha))

                cv2.line(frame, (x1, y1), (x2, y2), color, thickness,
                         lineType=cv2.LINE_AA)

        return frame

    def clear(self, name=None):
        """Clear trails. If name given, clear only that trail."""
        if name:
            self.trails.pop(name, None)
        else:
            self.trails.clear()


# ============================================================================
# Glow / Bloom Effect
# ============================================================================

def apply_glow(frame, intensity=0.6, blur_size=21):
    """
    Apply a bloom/glow effect to bright areas of the frame.
    Simulates light bleeding from bright pixels.
    """
    # Extract bright areas
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _, _, v = cv2.split(hsv)
    _, bright_mask = cv2.threshold(v, 180, 255, cv2.THRESH_BINARY)

    # Blur the bright areas
    bright = cv2.bitwise_and(frame, frame, mask=bright_mask)
    blur = cv2.GaussianBlur(bright, (blur_size, blur_size), 0)
    blur = cv2.GaussianBlur(blur, (blur_size, blur_size), 0)  # double blur for softer glow

    # Composite
    result = cv2.addWeighted(frame, 1.0, blur, intensity, 0)
    return result


def apply_edge_glow(frame, mask, color=(0, 255, 200), thickness=3, blur_size=15):
    """
    Apply a neon edge glow effect around a binary mask (e.g., body silhouette).
    """
    if mask is None:
        return frame

    # Ensure mask is uint8
    if mask.dtype != np.uint8:
        mask_u8 = (mask * 255).astype(np.uint8)
    else:
        mask_u8 = mask

    # Find edges
    edges = cv2.Canny(mask_u8, 50, 150)

    # Dilate edges
    kernel = np.ones((thickness, thickness), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Color the edges
    edge_colored = np.zeros_like(frame)
    edge_colored[edges > 0] = color

    # Blur for glow
    glow = cv2.GaussianBlur(edge_colored, (blur_size, blur_size), 0)

    # Composite
    result = cv2.add(frame, glow)
    return result


# ============================================================================
# Background Effects
# ============================================================================

def fade_frame(frame, factor=0.92):
    """Fade a frame toward black. Used for persistent trail effects."""
    return (frame.astype(np.float32) * factor).astype(np.uint8)


def generate_rings(width, height, cx, cy, time_val, count=8, color=(0, 100, 200)):
    """Generate concentric expanding rings."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(count):
        radius = int((time_val * 50 + i * 60) % max(width, height))
        alpha = max(0, 1.0 - radius / max(width, height))
        ring_color = tuple(int(c * alpha) for c in color)
        cv2.circle(canvas, (cx, cy), radius, ring_color, 2, lineType=cv2.LINE_AA)
    return canvas
