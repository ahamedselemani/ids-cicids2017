import { useEffect, useRef } from "react";

// Fond interactif : un réseau de machines (points) qui réagit à la souris.
// Quelques points rouges représentent du trafic suspect.
export default function ParticleBackground() {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas.getContext("2d");
    const reduit = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const souris = { x: -9999, y: -9999 };
    const ondes = [];
    let w = 0, h = 0, pts = [], raf = 0;

    const init = () => {
      const dpr = window.devicePixelRatio || 1;
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = w + "px";
      canvas.style.height = h + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const n = Math.min(120, Math.floor((w * h) / 14000));
      pts = Array.from({ length: n }, () => ({
        x: Math.random() * w,
        y: Math.random() * h,
        vx: (Math.random() - 0.5) * 0.35,
        vy: (Math.random() - 0.5) * 0.35,
        r: Math.random() * 1.5 + 1,
        menace: Math.random() < 0.08,
      }));
    };

    const bouge = (e) => { souris.x = e.clientX; souris.y = e.clientY; };
    const quitte = () => { souris.x = -9999; souris.y = -9999; };
    const clic = (e) => ondes.push({ x: e.clientX, y: e.clientY, r: 0 });

    const dessine = () => {
      ctx.clearRect(0, 0, w, h);

      // lueur qui suit le curseur
      if (souris.x > -999) {
        const g = ctx.createRadialGradient(souris.x, souris.y, 0, souris.x, souris.y, 280);
        g.addColorStop(0, "rgba(94,200,255,0.16)");
        g.addColorStop(1, "rgba(94,200,255,0)");
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      }

      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        const dx = p.x - souris.x, dy = p.y - souris.y;
        const d = Math.hypot(dx, dy);

        if (!reduit) {
          if (d < 140 && d > 0) { p.vx += (dx / d) * 0.06; p.vy += (dy / d) * 0.06; }
          p.vx *= 0.985; p.vy *= 0.985;
          p.vx += (Math.random() - 0.5) * 0.01;
          p.vy += (Math.random() - 0.5) * 0.01;
          p.x += p.vx; p.y += p.vy;
          if (p.x < 0 || p.x > w) p.vx *= -1;
          if (p.y < 0 || p.y > h) p.vy *= -1;
        }

        // liens entre points proches
        for (let j = i + 1; j < pts.length; j++) {
          const q = pts[j];
          const dist = Math.hypot(p.x - q.x, p.y - q.y);
          if (dist < 125) {
            const rouge = p.menace || q.menace;
            ctx.strokeStyle = rouge
              ? `rgba(255,107,122,${0.28 * (1 - dist / 125)})`
              : `rgba(110,170,230,${0.22 * (1 - dist / 125)})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(q.x, q.y);
            ctx.stroke();
          }
        }

        // lien vers le curseur
        if (d < 180) {
          ctx.strokeStyle = `rgba(94,200,255,${0.55 * (1 - d / 180)})`;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(souris.x, souris.y);
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(p.x, p.y, d < 140 ? p.r + 1 : p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.menace ? "rgba(255,107,122,0.95)" : "rgba(160,215,255,0.85)";
        ctx.fill();
      }

      // ondes au clic
      for (let k = ondes.length - 1; k >= 0; k--) {
        const o = ondes[k];
        o.r += 4;
        const a = 1 - o.r / 220;
        if (a <= 0) { ondes.splice(k, 1); continue; }
        ctx.strokeStyle = `rgba(94,200,255,${0.5 * a})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(o.x, o.y, o.r, 0, Math.PI * 2);
        ctx.stroke();
      }

      raf = requestAnimationFrame(dessine);
    };

    const visibilite = () => {
      cancelAnimationFrame(raf);
      if (!document.hidden) dessine();
    };

    init();
    dessine();
    window.addEventListener("resize", init);
    window.addEventListener("mousemove", bouge);
    window.addEventListener("mouseout", quitte);
    window.addEventListener("click", clic);
    document.addEventListener("visibilitychange", visibilite);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", init);
      window.removeEventListener("mousemove", bouge);
      window.removeEventListener("mouseout", quitte);
      window.removeEventListener("click", clic);
      document.removeEventListener("visibilitychange", visibilite);
    };
  }, []);

  return <canvas ref={ref} className="fond-reseau" aria-hidden="true" />;
}