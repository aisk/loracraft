import { describe, expect, it } from 'vitest'
import type { BaseModel, DatasetImage, Project, TrainSettings } from './api'
import { FAMILY_DEFAULTS, initialSettings, SAMPLING, samplingFor, switchModel } from './trainSettings'

const project: Project = { id: 1, name: 'My Hero!', kind: 'character', trigger: 'tok', notes: '', created_at: '' }

const image = (id: number, caption: string): DatasetImage => ({
  id,
  project_id: 1,
  filename: `${id}.png`,
  width: 1024,
  height: 1024,
  caption,
})

const model = (path: string, architecture: BaseModel['architecture'], extra: Partial<BaseModel> = {}): BaseModel => ({
  path,
  name: path,
  size_gb: 6,
  architecture,
  v_prediction: false,
  zero_terminal_snr: false,
  ...extra,
})

describe('initialSettings', () => {
  it('starts a fresh project from what suits it', () => {
    const images = Array.from({ length: 20 }, (_, i) => image(i, 'tok, red hair, smile'))
    const settings = initialSettings(project, images, null)
    expect(settings.architecture).toBe('sdxl')
    expect(settings.output_name).toBe('My_Hero_')
    expect(settings.network_dim).toBe(16)
    expect(settings.network_alpha).toBe(8)
    // 1600 target steps over ten rounds of twenty images.
    expect(settings.repeats).toBe(8)
    expect(settings.keep_tokens).toBe(1)
    expect(settings.shuffle_caption).toBe(true)
    expect(settings.min_snr_gamma).toBe(5)
    expect(settings.timestep_sampling).toBe('sigmoid')
    expect(settings.sample_prompts).toHaveLength(2)
    expect(settings.sample_prompts[0].prompt.startsWith('tok, ')).toBe(true)
    expect(settings.sample_prompts[0].negative_prompt).toBe(SAMPLING.sdxl.negative)
  })

  it('does not shuffle captions written as sentences', () => {
    const images = [image(1, 'a girl with long red hair stands in the rain, holding an umbrella')]
    expect(initialSettings(project, images, null).shuffle_caption).toBe(false)
  })

  it('inherits the last run, without sharing its objects', () => {
    const last = initialSettings(project, [], null)
    last.unet_lr = 3e-4
    last.base_model = '/models/a.safetensors'
    const settings = initialSettings(project, [], last)
    expect(settings).toEqual(last)
    settings.sample_prompts[0].prompt = 'changed'
    expect(last.sample_prompts[0].prompt).not.toBe('changed')
  })

  it('gives a run from before Anima the fields it lacks', () => {
    const old = initialSettings(project, [], null) as Partial<TrainSettings>
    delete old.architecture
    delete old.text_encoder
    delete old.vae
    delete old.timestep_sampling
    delete old.sigmoid_scale
    delete old.discrete_flow_shift
    const settings = initialSettings(project, [], old as TrainSettings)
    expect(settings).toMatchObject({ architecture: 'sdxl', text_encoder: null, vae: null, ...FAMILY_DEFAULTS.anima })
  })
})

describe('samplingFor', () => {
  it('tells turbo Anima models by their file name', () => {
    expect(samplingFor('sdxl', '/models/turbo-xl.safetensors')).toBe('sdxl')
    expect(samplingFor(undefined, '/models/a.safetensors')).toBe('sdxl')
    expect(samplingFor('anima', '/models/anima-preview.safetensors')).toBe('anima')
    expect(samplingFor('anima', 'C:\\models\\Anima-Turbo.safetensors')).toBe('animaTurbo')
    // Only the file's own name counts, not the folder it is in.
    expect(samplingFor('anima', '/turbo/anima-preview.safetensors')).toBe('anima')
  })
})

describe('switchModel', () => {
  it('resets SDXL-only settings and swaps preview defaults when moving to Anima', () => {
    const settings = initialSettings(project, [], null)
    switchModel(settings, '/sdxl.safetensors', model('/sdxl.safetensors', 'sdxl', { v_prediction: true, zero_terminal_snr: true }))
    expect(settings.prediction_type).toBe('v_prediction')
    expect(settings.zero_terminal_snr).toBe(true)
    settings.min_snr_gamma = 1
    settings.noise_offset = 0.05
    settings.timestep_sampling = 'uniform'
    settings.train_text_encoder = true
    settings.sample_prompts[1].negative_prompt = 'my own negative'

    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    expect(settings.architecture).toBe('anima')
    expect(settings.base_model).toBe('/anima.safetensors')
    expect(settings).toMatchObject(FAMILY_DEFAULTS.anima)
    // The SDXL fields are not Anima's, so they stay as they were.
    expect(settings.min_snr_gamma).toBe(1)
    expect(settings.prediction_type).toBe('epsilon')
    expect(settings.zero_terminal_snr).toBe(false)
    expect(settings.train_text_encoder).toBe(false)
    expect(settings.sample_prompts[0]).toMatchObject({
      steps: SAMPLING.anima.steps,
      cfg_scale: SAMPLING.anima.cfg_scale,
      negative_prompt: SAMPLING.anima.negative,
    })
    expect(settings.sample_prompts[1].negative_prompt).toBe('my own negative')
  })

  it('restores the SDXL loss settings when moving back from Anima', () => {
    const settings = initialSettings(project, [], null)
    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    settings.min_snr_gamma = null
    settings.text_encoder = '/qwen.safetensors'
    settings.vae = '/vae.safetensors'

    switchModel(settings, '/sdxl.safetensors', model('/sdxl.safetensors', 'sdxl'))
    expect(settings.architecture).toBe('sdxl')
    expect(settings.min_snr_gamma).toBe(5)
    expect(settings.noise_offset).toBeNull()
    expect(settings.text_encoder).toBeNull()
    expect(settings.vae).toBeNull()
    expect(settings.sample_prompts[0]).toMatchObject({ steps: SAMPLING.sdxl.steps, negative_prompt: SAMPLING.sdxl.negative })
  })

  it('switches previews between Anima and its turbo model', () => {
    const settings = initialSettings(project, [], null)
    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    switchModel(settings, '/anima-turbo.safetensors', model('/anima-turbo.safetensors', 'anima'))
    expect(settings.sample_prompts[0]).toMatchObject({ steps: 8, cfg_scale: 1, negative_prompt: SAMPLING.animaTurbo.negative })
  })

  it('only records the path of a model it does not know', () => {
    const settings = initialSettings(project, [], null)
    const before = structuredClone(settings)
    switchModel(settings, '/gone.safetensors', undefined)
    expect(settings).toEqual({ ...before, base_model: '/gone.safetensors' })
  })
})
