import { useState } from 'react'
import { Moon, Sun } from 'lucide-react'
import './theme.css'

type Theme = 'light' | 'dark'
const key = 'wardrobe-theme'

function apply(theme: Theme) {
  document.documentElement.dataset.theme = theme
  document.querySelector('meta[name="theme-color"]')?.setAttribute(
    'content', theme === 'dark' ? '#191d1b' : '#f8f7f4',
  )
}

let initial: Theme = 'dark'
try {
  if (localStorage.getItem(key) === 'light') initial = 'light'
} catch { /* Storage may be disabled in a private browser session. */ }
apply(initial)

export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(initial)
  const dark = theme === 'dark'

  function toggle() {
    const next = dark ? 'light' : 'dark'
    apply(next)
    setTheme(next)
    try { localStorage.setItem(key, next) } catch { /* Keep the session choice. */ }
  }

  return <button type="button" className="theme-toggle" onClick={toggle}
    aria-label="Тёмная тема" aria-pressed={dark}
    title={dark ? 'Включить светлую тему' : 'Включить тёмную тему'}>
    {dark ? <Sun size={18}/> : <Moon size={18}/>}
  </button>
}
