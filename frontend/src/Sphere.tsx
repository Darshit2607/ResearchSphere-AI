import { useEffect, useRef } from 'react'

// A projected point cloud gives the workspace its own vector-space illustration.
export function Sphere() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    function paint() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        d = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = w * d
      canvas.height = h * d
      const c = canvas.getContext('2d')
      if (!c) return
      c.scale(d, d)
      const cx = w * 0.54,
        cy = h * 0.52,
        r = Math.min(h * 0.38, w * 0.3)
      let seed = 71
      const random = () => {
        seed = (seed * 48271) % 2147483647
        return seed / 2147483647
      }
      for (let i = 0; i < 160; i++) {
        c.fillStyle = 'rgba(172,228,197,' + random() * 0.37 + ')'
        c.fillRect(random() * w, random() * h, 1, 1)
      }
      function orbit(rx: number, ry: number, rot: number, dashed: boolean) {
        c!.beginPath()
        c!.setLineDash(dashed ? [2, 5] : [])
        c!.strokeStyle = dashed ? '#568d775e' : '#78cfa06b'
        c!.lineWidth = 0.8
        c!.ellipse(cx, cy, r * rx, r * ry, rot, 0, Math.PI * 2)
        c!.stroke()
        c!.setLineDash([])
      }
      orbit(1.68, 0.49, -0.31, false)
      orbit(1.85, 0.61, -0.31, true)
      orbit(1.4, 0.77, 0.56, true)
      const glow = c.createRadialGradient(cx, cy, 0, cx, cy, r * 1.5)
      glow.addColorStop(0, '#327f5238')
      glow.addColorStop(0.7, '#4293631a')
      glow.addColorStop(1, '#41835700')
      c.fillStyle = glow
      c.fillRect(0, 0, w, h)
      for (let lat = 0; lat < 103; lat++) {
        const phi = (Math.PI * (lat + 0.5)) / 103
        const n = Math.round(Math.sin(phi) * 225)
        for (let j = 0; j < n; j++) {
          const theta = (2 * Math.PI * (j + 0.25 * Math.sin(lat))) / n
          const x = Math.sin(phi) * Math.cos(theta),
            y = Math.cos(phi),
            z = Math.sin(phi) * Math.sin(theta)
          if (z < -0.05) continue
          const bands = Math.sin(
            9 * phi +
              2.8 * Math.sin(theta * 3) +
              1.6 * Math.cos(phi * 4 - theta),
          )
          const light = Math.max(
            0.08,
            0.52 + 0.42 * (-x * 0.55 - y * 0.6 + z * 0.45) + bands * 0.25,
          )
          const alpha = light * (0.25 + 0.7 * random())
          c.fillStyle = 'rgba(136,247,168,' + alpha + ')'
          const px = cx + r * (x * 0.94 + y * 0.34),
            py = cy + r * (-x * 0.34 + y * 0.94)
          const dot = 0.49 + light * 0.65
          c.fillRect(px, py, dot, dot)
        }
      }
      for (const [x, y] of [
        [-0.97, -1.04],
        [1.33, 0.73],
        [-1.38, 0.49],
      ]) {
        const px = cx + x * r,
          py = cy + y * r
        c.strokeStyle = '#b4e6c393'
        c.beginPath()
        c.moveTo(px - 3, py)
        c.lineTo(px + 3, py)
        c.moveTo(px, py - 3)
        c.lineTo(px, py + 3)
        c.stroke()
      }
    }
    const observer = new ResizeObserver(paint)
    observer.observe(canvas)
    paint()
    return () => observer.disconnect()
  }, [])
  return <canvas ref={ref} className="sphere" aria-hidden="true" />
}
