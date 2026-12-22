import { describe, expect, it } from 'vitest'
import type { GeneratedImage, GenerationBatch, GenerationRequest, QueuedJob } from './api'
import {
  estimateSeconds,
  followModel,
  tidy,
  formFrom,
  fullRequest,
  markOf,
  matchesFilter,
  moveInRows,
  nextUndecided,
  plannedImages,
  promptParts,
  removeStyle,
  relocate,
  restoreForm,
  samePath,
  tally,
  trialCovers,
  trialRequest,
  useTrialStyle,
  waitingFor,
  withLocalDecisions,
} from './generation'

const source = (base_model: string): GenerationRequest['source'] => ({
  kind: 'local',
  architecture: 'sdxl',
  base_model,
  vae: null,
  text_encoder: null,
  prediction_type: 'epsilon',
  zero_terminal_snr: false,
  loras: [],
})

const request = (changes: Partial<GenerationRequest> = {}): GenerationRequest => ({
  purpose: 'full',
  source: source('a.safetensors'),
  sampling: { sampler: 'euler_a', steps: 28, cfg_scale: 5.5 },
  styles: ['best quality'],
  negative: 'lowres',
  preset: 'varied',
  direction: 'any',
  count: 120,
  own_prompts: [],
  images_per_prompt: 1,
  fixed_tags: [],
  seed: null,
  ...changes,
})

const image = (id: number, changes: Partial<GeneratedImage> = {}): GeneratedImage => ({
  id,
  batch_id: 1,
  index: id,
  style: '',
  content: '',
  caption: '',
  width: 832,
  height: 1216,
  seed: id,
  decision: '',
  image_id: null,
  state: 'ready',
  error: null,
  ...changes,
})

describe('the form', () => {
  it('asks for the pictures the user described, whatever is left in the text fields', () => {
    const form = formFrom(request(), 7)
    form.ownPrompts = '1girl, rain,\n\n  no humans, sea  \n'
    form.imagesPerPrompt = 2
    form.count = null // the field was emptied
    form.fixedTags = 'red eyes,, cat ears\n'
    expect(plannedImages(form)).toBe(4)
    expect(fullRequest(form)).toMatchObject({
      count: 0,
      own_prompts: ['1girl, rain', 'no humans, sea'],
      images_per_prompt: 2,
      fixed_tags: ['red eyes', 'cat ears'],
      seed: 7,
    })
  })

  it('comes back as it was left, and survives what an older version stored', () => {
    const fresh = formFrom(request(), 1)
    const left = { ...fresh, styles: ['oil', 'ink'], chosen: 1, count: null, seed: 9 }
    expect(restoreForm(JSON.parse(JSON.stringify(left)), fresh)).toEqual(left)
    expect(restoreForm({ styles: 'oil', chosen: 5, count: 'many', seed: null }, fresh)).toEqual({ ...fresh })
    expect(restoreForm(null, fresh)).toBe(fresh)
  })

  it('takes the settings of another model but keeps what the user wrote', () => {
    const form = formFrom(request())
    form.styles = ['best quality', 'watercolor']
    form.negative = 'hands'
    const turbo = { sampler: 'euler_a', steps: 8, cfg_scale: 1 } as const
    followModel(form, 'b', request({ source: source('b'), sampling: turbo, styles: ['score_7'], negative: 'score_1' }))
    expect(form.styles).toEqual(['score_7', 'watercolor'])
    expect(form.negative).toBe('hands')
    expect(form.sampling).toEqual(turbo)
    // And back: the suggestion of the model before is swapped again
    followModel(form, 'a', request())
    expect(form.styles).toEqual(['best quality', 'watercolor'])
  })

  it('keeps changed settings for a model that wants the same ones, and never sends an empty one', () => {
    const form = formFrom(request())
    form.sampling.steps = 40
    followModel(form, 'b', request({ source: source('b') }))
    expect(form.sampling.steps).toBe(40)
    ;(form.sampling as { cfg_scale: number | null }).cfg_scale = null
    expect(fullRequest(form).sampling).toEqual({ sampler: 'euler_a', steps: 40, cfg_scale: 5.5 })
  })

  it('sends the LoRAs that fit the model, and keeps the others for later', () => {
    const form = formFrom(request({ source: { ...source('a')!, loras: [{ path: 'x', weight: 0.8 }] } }))
    form.loras.push({ path: 'y', weight: null, architecture: 'anima' })
    expect(fullRequest(form).source?.loras).toEqual([{ path: 'x', weight: 0.8 }])
    followModel(form, 'b', request({ source: { ...source('b')!, architecture: 'anima' } }))
    expect(fullRequest(form).source?.loras).toEqual([{ path: 'y', weight: 1 }])
    expect(restoreForm({ ...form, loras: undefined }, formFrom(request())).loras).toEqual([])
  })

  it('finds its files again after they were moved', () => {
    const file = (path: string) => ({ path, name: path, size_gb: 1 })
    const base = { architecture: 'anima' as const, v_prediction: false, zero_terminal_snr: false }
    const found = {
      models: [{ ...file('D:\\other'), ...base }, { ...file('D:\\a'), ...base }],
      text_encoders: [file('D:\\te1'), file('D:\\te2')],
      vaes: [file('D:\\vae')],
      loras: [{ ...file('D:\\l'), architecture: 'anima' as const, tags: [] }],
    }
    const saved = { ...source('d:/a')!, architecture: 'anima' as const, text_encoder: 'D:/te2', vae: 'D:/gone' }
    const form = formFrom(request({ source: { ...saved, loras: [{ path: 'D:/l', weight: 1 }] } }))
    relocate(form, found)
    expect([form.model, form.source?.base_model, form.loras[0].path]).toEqual(['D:\\a', 'D:\\a', 'D:\\l'])
    expect([form.source?.text_encoder, form.source?.vae]).toEqual(['D:\\te2', 'D:\\vae'])
    relocate(form, { ...found, vaes: [] })
    expect(form.source).toBeNull()
  })

  it('knows a file by other spellings of its path', () => {
    expect(samePath('E:\\loras\\A.safetensors', 'e:/loras/a.safetensors')).toBe(true)
    expect(samePath('E:\\loras\\A.safetensors', 'e:/loras/b.safetensors')).toBe(false)
    expect(samePath(undefined, undefined)).toBe(false)
  })

  it('needs a new trial after a LoRA was changed, and takes them over from a trial', () => {
    const form = formFrom(request())
    const trial = trialRequest({ ...form, loras: [{ path: 'x', weight: 0.8, architecture: 'sdxl' }] })
    expect(trialCovers(trial, form)).toBe(false)
    useTrialStyle(form, trial, 'best quality')
    expect(trialCovers(trial, form)).toBe(true)
  })

  it('tidies prompts as the server does', () => {
    expect(tidy('<lora:foo:0.8>, cat, BREAK,  dog, ')).toBe('cat, dog')
    expect(tidy('猫BREAK狗')).toBe('猫,狗')
  })

  it('keeps the chosen look when another is removed', () => {
    const form = formFrom(request({ styles: ['a', 'b', 'c'] }))
    form.chosen = 2
    removeStyle(form, 0)
    expect(form.styles[form.chosen]).toBe('c')
    removeStyle(form, 1)
    expect(form.styles[form.chosen]).toBe('b')
  })
})

describe('promptParts', () => {
  it('tells what the caption leaves out, whatever the weights and escapes', () => {
    const parts = promptParts('(watercolor \\(medium\\):1.3), 1girl, (red umbrella:1.2), star \\(sky\\), [rain]', 'tok, 1girl, red umbrella, star (sky), rain')
    expect(parts.map((p) => p.leftOut)).toEqual([true, false, false, false, false])
    expect(parts[0].text).toBe('(watercolor \\(medium\\):1.3)')
  })
})

describe('promptParts with loose spelling', () => {
  it('knows tags with underscores and groups that touch', () => {
    expect(promptParts('blue_hair, (red hat)(smile:1.2)', 'blue hair, red hat, smile').map((p) => p.leftOut)).toEqual([false, false, false])
  })
})

describe('a trial', () => {
  it('draws the same three contents in each look, the own ones first', () => {
    const form = formFrom(request({ styles: ['oil', ' oil, ', '', 'ink'] }))
    form.ownPrompts = 'a cat'
    form.imagesPerPrompt = 10
    expect(trialRequest(form)).toMatchObject({
      purpose: 'trial',
      styles: ['oil', 'ink'],
      own_prompts: ['a cat'],
      images_per_prompt: 1,
      count: 2,
    })
    expect(trialRequest(form).seed).toBe(trialRequest(formFrom(request())).seed)
  })

  it('is out of date once the look, the model or the settings have changed', () => {
    const form = formFrom(request({ styles: ['oil'] }))
    const trial = trialRequest(form)
    expect(trialCovers(trial, form)).toBe(true)
    form.count = 3 // no matter of looks
    expect(trialCovers(trial, form)).toBe(true)
    form.styles.push('ink')
    expect(trialCovers(trial, form)).toBe(false)
  })

  it('gives the form its look together with the model it was drawn with', () => {
    const form = formFrom(request({ styles: ['oil', 'ink'] }))
    useTrialStyle(form, request({ styles: ['ink'] }), 'ink')
    expect(form.chosen).toBe(1)
    useTrialStyle(form, request({ source: source('older'), styles: ['pencil'] }), 'pencil')
    expect(form.styles).toEqual(['oil', 'ink', 'pencil'])
    expect(form.styles[form.chosen]).toBe('pencil')
    expect(form.model).toBe('older')
  })
})

describe('batches', () => {
  it('estimates only from the same model', () => {
    const batches = [
      { seconds_per_image: null, request: request() },
      { seconds_per_image: 30, request: request() },
    ] as GenerationBatch[]
    expect(estimateSeconds(batches, 'A.safetensors', 4)).toBe(120)
    expect(estimateSeconds(batches, 'other', 4)).toBeNull()
  })

  it('names what is in front, and whose it is', () => {
    const job = (project_id: number, kind: QueuedJob['kind']): QueuedJob => ({
      kind,
      id: 1,
      project_id,
      project_name: `P${project_id}`,
      status: 'running',
    })
    expect(waitingFor([], 1)).toBeNull()
    expect(waitingFor([job(1, 'training')], 1)).toEqual({ kind: 'training', project: null, more: 0 })
    expect(waitingFor([job(2, 'generation'), job(1, 'training')], 1)).toEqual({ kind: 'generation', project: 'P2', more: 1 })
  })
})

describe('candidates', () => {
  it('does not let an answer that was under way undo a decision', () => {
    const local = new Map([
      [1, { decision: 'kept', settledAt: null }],
      [2, { decision: 'kept', settledAt: 8 }],
      [3, { decision: 'kept', settledAt: 3 }],
    ] as const)
    const list = [image(1), image(2), image(3), image(4)]
    expect(withLocalDecisions(list, local, 5).map((i) => i.decision)).toEqual(['kept', 'kept', '', ''])
  })

  it('counts what can still be added apart from what is in the dataset', () => {
    const images = [
      image(1, { decision: 'kept', image_id: 5 }),
      image(2, { decision: 'kept' }),
      image(3, { decision: 'discarded' }),
      image(4),
      image(5),
      image(6, { state: 'pending' }),
    ]
    expect(tally(images, new Set([4]))).toEqual({ all: 5, added: 1, kept: 1, discarded: 1, redraw: 1, undecided: 1 })
    expect(images.filter((i) => matchesFilter(i, 'kept', new Set())).map((i) => i.id)).toEqual([1, 2])
    expect(images.filter((i) => matchesFilter(i, 'undecided', new Set([4]))).map((i) => i.id)).toEqual([5, 6])
  })

  it('drops the wish to redraw once the picture has a decision', () => {
    expect(markOf(image(1), new Set([1]))).toBe('redraw')
    expect(markOf(image(1, { decision: 'discarded' }), new Set([1]))).toBe('discarded')
  })

  it('goes on to the next picture that needs a decision, or stays', () => {
    const images = [image(1), image(2, { decision: 'kept' }), image(3, { state: 'pending' }), image(4)]
    expect(nextUndecided(images, 1, new Set())).toBe(4)
    expect(nextUndecided(images, 4, new Set())).toBe(4)
  })

  it('moves up and down to the picture nearest in the next row', () => {
    const boxes = [
      { left: 0, top: 0, width: 100 },
      { left: 110, top: 0, width: 200 },
      { left: 0, top: 210, width: 200 },
      { left: 210, top: 210, width: 100 },
    ]
    expect(moveInRows(boxes, 1, 'ArrowDown')).toBe(3)
    expect(moveInRows(boxes, 2, 'ArrowUp')).toBe(0)
    expect(moveInRows(boxes, 3, 'ArrowDown')).toBe(3)
    expect(moveInRows(boxes, 3, 'ArrowRight')).toBe(3)
    expect(moveInRows(boxes, -1, 'ArrowRight')).toBe(0)
  })
})
