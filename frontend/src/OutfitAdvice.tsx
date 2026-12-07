import { useEffect, useRef, useState } from 'react'

import { ChevronDown, Shirt } from 'lucide-react'

type Garment = {id: string | number; name?: string; category?: string; image_url: string; category3?: string}
type Piece = {query: string; categories: string[]; noun: RegExp; colour: RegExp}

const tank: Piece = {query: 'белая майка', categories: ['Верх'], noun: /майк|топ/, colour: /бел/}
const cardigan: Piece = {query: 'бежевый кардиган', categories: ['Верх', 'Верхняя одежда'], noun: /кардиган/, colour: /бежев/}
const jeans: Piece = {query: 'синие джинсы', categories: ['Брюки'], noun: /джинс/, colour: /син/}
const trousers: Piece = {query: 'чёрные брюки', categories: ['Брюки'], noun: /брюк|джинс/, colour: /черн/}
const blazer: Piece = {query: 'чёрный жакет', categories: ['Верхняя одежда', 'Верх'], noun: /жакет|пиджак/, colour: /черн/}
const shirt: Piece = {query: 'белая рубашка', categories: ['Верх'], noun: /рубашк/, colour: /бел/}

function normalized(value = '') { return value.toLowerCase().replaceAll('ё', 'е') }

function advice(item: Garment): [string, Piece[]] {
  const name = normalized(item.name)
  if (item.category === 'Брюки' || item.category === 'Юбки') {
    if (/сер(?:ые|ая|ый|ое)/.test(name)) return ['Серый сочетается с белым, бежевым и чёрным. Для светлого комплекта добавьте белую майку и бежевый кардиган.', [tank, cardigan]]
    return ['Белая рубашка даёт нейтральную основу. Чёрный жакет добавит более строгий силуэт.', [shirt, blazer]]
  }
  if (item.category === 'Платья') return ['Поверх платья можно надеть бежевый кардиган для мягкого сочетания или чёрный жакет для контраста.', [cardigan, blazer]]
  if (item.category === 'Верх') {
    if (/кардиган|жакет|пиджак/.test(name)) return ['Под этот слой можно надеть белую майку и добавить синие джинсы.', [tank, jeans]]
    if (/бел|бежев|светл/.test(name)) return ['Чёрные брюки подчеркнут светлый верх. Бежевый кардиган добавит второй слой.', [trousers, cardigan]]
    return ['Синие джинсы подойдут для повседневного комплекта. Чёрные брюки сделают сочетание более строгим.', [jeans, trousers]]
  }
  return ['Попробуйте простую основу из белой рубашки и синих джинсов.', [shirt, jeans]]
}

export function OutfitAdvice({item, wardrobe, onPhoto}: {item: Garment; wardrobe: Garment[]; onPhoto: (item: Garment) => void}) {
  const [reason, pieces] = advice(item)
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<Garment[]>([])
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const controller = useRef<AbortController | null>(null)
  useEffect(() => () => controller.current?.abort(), [])

  async function find(description: string) {
    controller.current?.abort()
    const request = new AbortController()
    controller.current = request
    setQuery(description); setResults([]); setError(''); setLoading(true)
    const form = new FormData()
    form.set('source', 'demo'); form.set('text', description); form.set('limit', '5')
    try {
      const response = await fetch('/api/search', {method: 'POST', body: form, signal: request.signal})
      const data = await response.json()
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Ошибка поиска')
      if (!request.signal.aborted) setResults(data.items)
    } catch (e) {
      if (!request.signal.aborted) setError((e as Error).message)
    } finally {
      if (!request.signal.aborted) setLoading(false)
    }
  }

  return <details className="outfit-advice"><summary className="outfit-toggle">
      <Shirt size={19} aria-hidden="true"/><span>С чем носить</span><ChevronDown className="outfit-chevron" size={18} aria-hidden="true"/>
    </summary>
    <p>{reason}</p>
    {pieces.map(piece => {
      const owned = wardrobe.filter(other => other.id !== item.id && piece.categories.includes(other.category || '') &&
        piece.noun.test(normalized(other.name)) && piece.colour.test(normalized(other.name)))
      return <div key={piece.query}>
        {owned.map(other => <button className="similar-action" key={other.id} onClick={() => onPhoto(other)}>В гардеробе: {other.name} · Найти похожее по фото</button>)}
        <button className="similar-action" onClick={() => find(piece.query)}>Найти в каталоге: {piece.query}</button>
      </div>
    })}
    {query && <div aria-live="polite"><strong>{query}</strong>
      {loading ? <p>Ищем в каталоге…</p> : error ? <p role="alert">{error}</p> : !results.length ? <p>Вещи не найдены.</p> :
        results.map(other => <button key={other.id} className="outfit-result" onClick={() => onPhoto(other)}>
          <img src={other.image_url} alt="" loading="lazy"/><span>{other.category3}<small>Найти похожее по фото</small></span>
        </button>)}
    </div>}
  </details>
}
