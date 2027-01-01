import math
from typing import List, Tuple, Optional


class Body:
    __slots__ = ("name", "x", "y", "vx", "vy", "mass")

    def __init__(self, name: str, x: float, y: float, vx: float, vy: float, mass: float):
        self.name = name
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.mass = mass


class QuadNode:
    def __init__(self, cx: float, cy: float, size: float):
        self.cx = cx
        self.cy = cy
        self.size = size
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.body: Optional[Body] = None
        self.children: Optional[List[QuadNode]] = None

    def insert(self, body: Body, depth: int = 0) -> None:
        if depth > 32:
            self.total_mass += body.mass
            return
        if self.body is None and self.children is None:
            self.body = body
            self.total_mass = body.mass
            self.com_x, self.com_y = body.x, body.y
            return

        if self.children is None:
            half, q = self.size / 2.0, self.size / 4.0
            self.children = [
                QuadNode(self.cx - q, self.cy - q, half),  # 0: SW
                QuadNode(self.cx + q, self.cy - q, half),  # 1: SE
                QuadNode(self.cx - q, self.cy + q, half),  # 2: NW
                QuadNode(self.cx + q, self.cy + q, half),  # 3: NE
            ]
            old = self.body
            self.body = None
            if old is not None:
                idx_old = (1 if old.x >= self.cx else 0) + (2 if old.y >= self.cy else 0)
                self.children[idx_old].insert(old, depth + 1)

        idx = (1 if body.x >= self.cx else 0) + (2 if body.y >= self.cy else 0)
        self.children[idx].insert(body, depth + 1)

        new_m = self.total_mass + body.mass
        self.com_x = (self.com_x * self.total_mass + body.x * body.mass) / new_m
        self.com_y = (self.com_y * self.total_mass + body.y * body.mass) / new_m
        self.total_mass = new_m

    def compute_force(self, body: Body, theta: float, G: float, eps: float) -> Tuple[float, float, int]:
        if self.total_mass == 0.0:
            return 0.0, 0.0, 1
        dx = self.com_x - body.x
        dy = self.com_y - body.y
        dist_sq = dx * dx + dy * dy

        if self.children is None:
            if self.body is body or dist_sq == 0.0:
                return 0.0, 0.0, 1
            dist = math.sqrt(dist_sq + eps * eps)
            f = (G * body.mass * self.total_mass) / (dist ** 3)
            return f * dx, f * dy, 1

        dist = math.sqrt(dist_sq)
        if dist > 0.0 and (self.size / dist) < theta:
            dist_soft = math.sqrt(dist_sq + eps * eps)
            f = (G * body.mass * self.total_mass) / (dist_soft ** 3)
            return f * dx, f * dy, 1

        fx, fy, visits = 0.0, 0.0, 1
        for child in self.children:
            cfx, cfy, c_vis = child.compute_force(body, theta, G, eps)
            fx += cfx
            fy += cfy
            visits += c_vis
        return fx, fy, visits


class BarnesHutSimulator:
    def __init__(self, bodies: List[Body], G: float = 1.0, theta: float = 0.5, softening: float = 0.1):
        self.bodies = bodies
        self.G = G
        self.theta = theta
        self.softening = softening

    def build_tree(self) -> QuadNode:
        min_x = min(b.x for b in self.bodies)
        max_x = max(b.x for b in self.bodies)
        min_y = min(b.y for b in self.bodies)
        max_y = max(b.y for b in self.bodies)
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0
        size = max(max_x - min_x, max_y - min_y) * 1.1 + 1.0
        root = QuadNode(cx, cy, size)
        for b in self.bodies:
            root.insert(b)
        return root

    def step(self, dt: float) -> int:
        root = self.build_tree()
        total_node_evals = 0
        forces: List[Tuple[float, float]] = []
        for b in self.bodies:
            fx, fy, evals = root.compute_force(b, self.theta, self.G, self.softening)
            forces.append((fx, fy))
            total_node_evals += evals

        for b, (fx, fy) in zip(self.bodies, forces):
            ax = fx / b.mass
            ay = fy / b.mass
            b.vx += ax * dt
            b.vy += ay * dt
            b.x += b.vx * dt
            b.y += b.vy * dt
        return total_node_evals

    def kinetic_energy(self) -> float:
        return sum(0.5 * b.mass * (b.vx ** 2 + b.vy ** 2) for b in self.bodies)


def direct_force(target: Body, bodies: List[Body], G: float, eps: float) -> Tuple[float, float]:
    fx, fy = 0.0, 0.0
    for b in bodies:
        if b is target:
            continue
        dx = b.x - target.x
        dy = b.y - target.y
        dist = math.sqrt(dx * dx + dy * dy + eps * eps)
        f = (G * target.mass * b.mass) / (dist ** 3)
        fx += f * dx
        fy += f * dy
    return fx, fy


def main() -> None:
    G = 10.0
    bodies = [Body("CentralStar", 0.0, 0.0, 0.0, 0.0, 500.0)]
    num_satellites = 24
    for i in range(1, num_satellites + 1):
        r = 10.0 + i * 3.0
        angle = (2.0 * math.pi * i) / num_satellites
        v = math.sqrt(G * 500.0 / r)
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        vx = -v * math.sin(angle)
        vy = v * math.cos(angle)
        bodies.append(Body(f"Sat_{i:02d}", x, y, vx, vy, 1.0))

    sim = BarnesHutSimulator(bodies, G=G, theta=0.5, softening=0.2)
    root = sim.build_tree()

    test_body = bodies[1]
    bh_fx, bh_fy, _ = root.compute_force(test_body, theta=0.5, G=G, eps=0.2)
    dir_fx, dir_fy = direct_force(test_body, bodies, G=G, eps=0.2)
    err = math.hypot(bh_fx - dir_fx, bh_fy - dir_fy) / math.hypot(dir_fx, dir_fy)

    print("=== Barnes-Hut N-Body Gravity Simulator ===")
    print(f"Bodies: {len(bodies)} | Theta threshold: {sim.theta} | G: {sim.G}")
    print(f"Force check for {test_body.name}: BH=({bh_fx:.4e}, {bh_fy:.4e}) vs Direct=({dir_fx:.4e}, {dir_fy:.4e})")
    print(f"Relative force approximation error: {err * 100:.3f}%")
    print("\nRunning orbital integration (symplectic Euler, dt=0.05)...")

    dt = 0.05
    for step in range(1, 101):
        evals = sim.step(dt)
        if step % 25 == 0 or step == 1:
            ke = sim.kinetic_energy()
            b1 = bodies[1]
            r = math.hypot(b1.x, b1.y)
            print(f"Step {step:3d} | Time {step * dt:5.2f}s | KE: {ke:9.2f} | Sat_01 (r={r:5.2f}, x={b1.x:6.2f}, y={b1.y:6.2f}) | Node visits: {evals}")

    print(f"\nSimulation finished. Average interactions evaluated per step: {evals} (vs {len(bodies)**2} exhaustive pairs).")


if __name__ == "__main__":
    main()
