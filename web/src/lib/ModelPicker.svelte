<!-- Which base model to train on or draw with, the parts Anima needs besides it, and where to look for them. -->
<script lang="ts">
  import type { BaseModel, ModelFile, TrainSettings } from './api'
  import { t } from './i18n/index.svelte'
  import { examplePath } from './paths'
  import { samplingFor } from './trainSettings'

  let {
    settings,
    vPredictionHelp,
    turboHelp,
    models,
    textEncoders,
    vaes,
    loaded,
    selected,
    partsMissing,
    dir = $bindable(),
    onpick,
    onadddir,
  }: {
    settings: Pick<TrainSettings, 'architecture' | 'base_model' | 'text_encoder' | 'vae'>
    /** What it means here that the model is a v-prediction, or a turbo one. */
    vPredictionHelp: string
    turboHelp: string
    models: BaseModel[]
    textEncoders: ModelFile[]
    vaes: ModelFile[]
    loaded: boolean
    selected: BaseModel | undefined
    partsMissing: boolean
    dir: string
    onpick: (path: string) => void
    onadddir: () => void
  } = $props()

  const anima = $derived(settings.architecture === 'anima')
  const turbo = $derived(samplingFor(settings.architecture, settings.base_model) === 'animaTurbo')
  const sdxlModels = $derived(models.filter((m) => m.architecture === 'sdxl'))
  const animaModels = $derived(models.filter((m) => m.architecture === 'anima'))
</script>

{#if models.length}
  <select class="select select-sm base" value={settings.base_model} onchange={(e) => onpick(e.currentTarget.value)}>
    {#each [{ label: 'SDXL', list: sdxlModels }, { label: 'Anima', list: animaModels }] as group (group.label)}
      {#if group.list.length}
        <optgroup label={group.label}>
          {#each group.list as model (model.path)}
            <option value={model.path}>{t().setup.modelOption(model.name, model.size_gb)}</option>
          {/each}
        </optgroup>
      {/if}
    {/each}
  </select>
  {#if selected?.v_prediction}
    <p class="help">{vPredictionHelp}</p>
  {/if}
  {#if anima}
    <p class="help">{t().setup.animaParts}</p>
    <div class="parts">
      <label>
        <span>{t().setup.textEncoder}</span>
        {#if textEncoders.length}
          <select class="select select-sm" bind:value={settings.text_encoder}>
            {#each textEncoders as file (file.path)}<option value={file.path}>{t().setup.modelOption(file.name, file.size_gb)}</option>{/each}
          </select>
        {:else}
          <span class="warn">{t().setup.textEncoderMissing}</span>
        {/if}
      </label>
      <label>
        <span>VAE</span>
        {#if vaes.length}
          <select class="select select-sm" bind:value={settings.vae}>
            {#each vaes as file (file.path)}<option value={file.path}>{t().setup.modelOption(file.name, file.size_gb)}</option>{/each}
          </select>
        {:else}
          <span class="warn">{t().setup.vaeMissing}</span>
        {/if}
      </label>
    </div>
    {#if turbo}
      <p class="help">{turboHelp}</p>
    {/if}
  {/if}
{/if}
{#if loaded && (!models.length || partsMissing)}
  <p class="help">{models.length ? t().setup.animaPartsDirHelp : t().setup.modelDirHelp}</p>
  <div class="line">
    <input type="text" class="input input-sm mono wide" placeholder={examplePath('ComfyUI', 'models', 'checkpoints')} bind:value={dir} />
    <button class="btn btn-sm" disabled={!dir.trim()} onclick={onadddir}>{t().setup.useFolder}</button>
  </div>
{/if}

<style>
  .base {
    max-width: 420px;
  }
  .help {
    margin: 0;
    color: var(--text-2);
    line-height: 1.6;
  }
  .parts {
    display: grid;
    grid-template-columns: auto minmax(0, 420px);
    gap: var(--space-2) var(--space-3);
    align-items: center;
  }
  .parts label {
    display: contents;
  }
  .parts label > span:first-child {
    color: var(--text-2);
  }
  .warn {
    color: var(--warn);
    font-size: var(--text-sm);
  }
  .line {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .wide {
    flex: 1;
  }
  .mono {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
  }
</style>
