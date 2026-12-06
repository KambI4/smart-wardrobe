import { useEffect, useState } from 'react'
import { ArrowLeft, Check, Search } from 'lucide-react'
import './discovery.css'

type Item = {
  id: number | string
  name?: string
  category3?: string
  item_ID?: string
  image_url: string
}
type Collection = 'wardrobe' | 'demo'
type SearchResult = { items: Item[]; catalog_size: number; method?: string; search_note?: string | null }
export type SearchModel = 'original' | 'adapted'

// experiments/colour-001: 5% of correctly coloured catalogue results carry a title naming another colour variant.
export const CATALOGUE_TITLE_NOTE = 'Названия взяты из каталога Fashion200K: у разных расцветок одного товара там часто одно название, поэтому цвет в названии может не совпадать с фото. Ориентируйтесь на фотографию.'

// Recall@5 on the sealed Fashion200K test (experiments/comparison-001): same item, other view, 150 candidates.
export function ModelSelect({value, onChange}: {value: SearchModel; onChange: (value: SearchModel) => void}) {
  return <label title="Recall@5 на отложенном тесте Fashion200K: другой ракурс той же вещи среди 150 товаров">
    Модель <select value={value} onChange={e => onChange(e.target.value as SearchModel)}>
      <option value="original">Исходный CLIP · Recall@5 73,3%</option>
      <option value="adapted">Дообученный CLIP · Recall@5 82,0%</option>
    </select></label>
}
type Comparison = {
  query: Item
  target: Item
  models: { method: string; rank: number; gallery_size: number; items: Item[] }[]
}

function useResult<T>(url: string) {
  const [result, setResult] = useState<{url: string; value?: T; error?: string}>()
  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch(url, {signal: controller.signal})
        const body = await response.json()
        if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Ошибка сервера')
        if (!controller.signal.aborted) setResult({url, value: body})
      } catch (error) {
        if (!controller.signal.aborted) setResult({url, error: (error as Error).message})
      }
    }
    void load()
    return () => controller.abort()
  }, [url])
  return result?.url === url ? result : undefined
}

function Reference({item, label}: {item: Item; label: string}) {
  return <div className="reference">
    <img src={item.image_url} alt={item.name || item.category3}/>
    <div><small>{label}</small><strong>{item.name || item.category3}</strong>
      {item.item_ID && <small>ID {item.item_ID}</small>}</div>
  </div>
}

export function Similar({item, back}: {item: Item; back: () => void}) {
  const origin = typeof item.id === 'number' ? 'demo' : 'wardrobe'
  const [source, setSource] = useState<Collection>(origin)
  const [draft, setDraft] = useState('')
  const [refinement, setRefinement] = useState('')
  const [model, setModel] = useState<SearchModel>('adapted')
  const result = useResult<SearchResult>(`/api/similar/${origin}/${encodeURIComponent(item.id)}?source=${source}&refinement=${encodeURIComponent(refinement)}&model=${model}`)
  return <section className="discovery">
    <button className="secondary" onClick={back}><ArrowLeft size={16}/>Назад к карточкам</button>
    <h1>Похожие вещи</h1>
    <div className="discovery-controls">
      <Reference item={item} label="Поиск по фотографии"/>
      <label>Где искать <select value={source} onChange={e => setSource(e.target.value as Collection)}>
        <option value="wardrobe">Мой гардероб</option><option value="demo">Демонстрационный каталог</option>
      </select></label>
      <ModelSelect value={model} onChange={setModel}/>
    </div>
    <form className="query" onSubmit={e => {e.preventDefault(); setRefinement(draft.trim())}}>
      <input aria-label="Уточнение к фотографии" placeholder="Например, такое же, но бордовое" value={draft} maxLength={500} onChange={e => setDraft(e.target.value)}/>
      <button className="primary">Найти</button>
    </form>
    {!result && <p role="status">Ищем похожие вещи…</p>}
    {result?.error && <p role="alert" className="error">{result.error}</p>}
    {result?.value && (result.value.items.length ? <>
      <p>Показано {result.value.items.length} из {result.value.catalog_size} · по убыванию сходства · {result.value.method}</p>
      {result.value.search_note && <p className="help">{result.value.search_note}</p>}
      {result.value.items.some(other => !other.name) && <p className="notice">{CATALOGUE_TITLE_NOTE}</p>}
      <div className="grid">{result.value.items.map(other => <article className="card" key={other.id}>
        <div className="photo"><img loading="lazy" src={other.image_url} alt={other.name || other.category3}/></div>
        <div className="card-content"><h3>{other.name || other.category3}</h3></div>
      </article>)}</div></> : <div className="empty"><Search size={28}/><h2>Пока нечего сравнивать</h2>
        <p>Выберите другую коллекцию или добавьте ещё одну вещь в гардероб.</p></div>)}
  </section>
}

const cases = {
  gained: 'Оливковое платье · результат улучшился',
  lost: 'Чёрное платье · результат ухудшился',
  both_hit: 'Обе модели нашли вещь',
  both_missed: 'Обе модели пропустили вещь',
}

export function CompareModels() {
  const [example, setExample] = useState('gained')
  const result = useResult<Comparison>(`/api/comparison?case=${example}`)
  const data = result?.value
  return <section className="discovery">
    <h1>Сравнить модели</h1>
    <p>Сохранённые результаты теста Fashion200K. Задача модели — найти другой ракурс той же вещи.</p>
    <label className="case-select">Тестовый пример <select value={example} onChange={e => setExample(e.target.value)}>
      {Object.entries(cases).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
    </select></label>
    {!result && <p role="status">Загружаем результаты…</p>}
    {result?.error && <p role="alert" className="error">{result.error}</p>}
    {data && <>
      <div className="compare-references"><Reference item={data.query} label="Фотография запроса"/>
        <Reference item={data.target} label="Правильный ракурс"/></div>
      <div className="compare-columns">{data.models.map(model => <section key={model.method}>
        <h2>{model.method === 'CLIP' ? 'Исходный CLIP' : 'CLIP после дообучения'}</h2>
        <p>Правильный ракурс на {model.rank}-м месте из {model.gallery_size}</p>
        <ol>{model.items.map((item,index) => <li key={item.id} className={item.id === data.target.id ? 'match' : ''}>
          <span>{index + 1}</span><img src={item.image_url} alt={item.category3}/>
          <div>{item.category3}{item.id === data.target.id && <strong><Check size={14}/>Та же вещь</strong>}</div>
        </li>)}</ol>
      </section>)}</div>
    </>}
  </section>
}
