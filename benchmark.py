import time
import io
import sys
import json
import random
import statistics as stats
from contextlib import redirect_stdout
import numpy as np

import click
import torch

from melo.api import TTS


def set_global_seed(seed: int, deterministic: bool = False):
    if seed is None:
        return
    random.seed(seed)
    try:
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def pick_speaker_id(model, speaker_name=None):
    spk2id = model.hps.data.spk2id
    if speaker_name is not None:
        if speaker_name not in spk2id:
            raise click.ClickException(f"Speaker '{speaker_name}' not found. Available: {list(spk2id.keys())[:10]} ...")
        return spk2id[speaker_name], speaker_name
    # heuristic defaults per language
    lang = model.language
    default_map = {
        'EN': 'EN-Default',
        'ZH_MIX_EN': 'EN-Default',
        'JP': None,
        'FR': None,
        'SP': None,
        'ES': None,
        'KR': None,
    }
    cand = default_map.get(lang)
    if cand and cand in spk2id:
        return spk2id[cand], cand
    # fallback: first entry
    name, spkid = next(iter(spk2id.items()))
    return spkid, name


def parse_profile_output(text):
    stage_times = {}
    capture = False
    for line in text.splitlines():
        if line.strip().startswith('[TTS Profile] Summary'):
            capture = True
            continue
        if capture and line.strip().startswith('- '):
            try:
                # format: " - key: value"
                _, rest = line.split('-', 1)
                key, val = rest.strip().split(':', 1)
                stage_times[key.strip()] = float(val.strip())
            except Exception:
                pass
    return stage_times


@click.command()
@click.option('--language', '-l', default='EN', help='Model language code (e.g., EN, ZH, JP).')
@click.option('--ckpt_path', '-m', default=None, help='Optional checkpoint path.')
@click.option('--text', '-t', default='Did you ever hear a folk tale about a giant turtle?', help='Text to synthesize.')
@click.option('--speaker', '-s', default=None, help='Optional speaker name from spk2id.')
@click.option('--repeats', '-r', default=5, type=int, help='Number of timed runs.')
@click.option('--warmup', default=1, type=int, help='Warmup runs (not timed).')
@click.option('--speed', default=1.0, type=float, help='Speech speed scaling.')
@click.option('--profile_stages', is_flag=True, help='Parse and average per-stage timings from profiler output.')
@click.option('--device', default='auto', help="Device string: 'auto', 'cpu', 'cuda', 'mps', or 'cuda:0'.")
@click.option('--compare_compile', is_flag=True, help='Run comparison with torch.compile disabled vs enabled.')
@click.option('--seed', type=int, default=None, help='Base RNG seed for reproducibility; reseeds each run as seed+i.')
@click.option('--deterministic', is_flag=True, help='Enable cuDNN deterministic mode and disable benchmark.')
@click.option('--save_json', type=str, default=None, help='Optional path to save results as JSON.')
def main(language, ckpt_path, text, speaker, repeats, warmup, speed, profile_stages, device, compare_compile, seed, deterministic, save_json):
    def build_model(language, ckpt_path, device, compile_enabled: bool):
        orig_compile = getattr(TTS, '_maybe_compile_decoder', None)
        try:
            if not compile_enabled and orig_compile is not None:
                TTS._maybe_compile_decoder = lambda self: None
            return TTS(language=language, device=device, ckpt_path=ckpt_path)
        finally:
            if orig_compile is not None:
                TTS._maybe_compile_decoder = orig_compile

    def run_single_benchmark(model, label: str):
        speaker_id, speaker_name = pick_speaker_id(model, speaker)
        sr = model.hps.data.sampling_rate
        device_used = model.device

        print(f"Benchmark config [{label}]:")
        print(f" - language: {language}")
        print(f" - speaker: {speaker_name}")
        print(f" - device: {device_used}")
        print(f" - repeats: {repeats} (warmup {warmup})")
        print(f" - speed: {speed}")
        print(f" - sample_rate: {sr}")
        print()

        # warmup
        set_global_seed(seed, deterministic)
        for _ in range(warmup):
            _ = model.tts_to_file(text, speaker_id, output_path=None, speed=speed, quiet=True, profile=False)

        times, audio_secs, stages_all = [], [], []
        for i in range(repeats):
            set_global_seed(seed + i if seed is not None else None, deterministic)
            if profile_stages:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    t0 = time.perf_counter()
                    audio = model.tts_to_file(text, speaker_id, output_path=None, speed=speed, quiet=True, profile=True)
                    t1 = time.perf_counter()
                out = buf.getvalue()
                stages = parse_profile_output(out)
                if stages:
                    stages_all.append(stages)
            else:
                t0 = time.perf_counter()
                audio = model.tts_to_file(text, speaker_id, output_path=None, speed=speed, quiet=True, profile=False)
                t1 = time.perf_counter()
            elapsed = t1 - t0
            times.append(elapsed)
            audio_secs.append(len(audio) / sr)
            print(f"Run {i+1}/{repeats} [{label}]: time={elapsed:.4f}s, audio={audio_secs[-1]:.3f}s, RTF={elapsed/audio_secs[-1]:.3f}, xRT={audio_secs[-1]/elapsed:.3f}")

        print()
        mean_t = stats.fmean(times)
        p50_t = stats.median(times)
        p90_t = stats.quantiles(times, n=10)[8] if repeats >= 10 else None
        mean_audio = stats.fmean(audio_secs)
        mean_rtf = mean_t / mean_audio
        mean_xrt = mean_audio / mean_t

        print(f"Summary (end-to-end) [{label}]:")
        print(f" - mean time: {mean_t:.4f}s")
        print(f" - median time: {p50_t:.4f}s")
        if p90_t:
            print(f" - p90 time: {p90_t:.4f}s")
        print(f" - mean audio len: {mean_audio:.3f}s")
        print(f" - mean RTF (elapsed/audio): {mean_rtf:.3f}")
        print(f" - mean xRT (audio/elapsed): {mean_xrt:.3f}")

        if profile_stages and stages_all:
            agg = {}
            for d in stages_all:
                for k, v in d.items():
                    agg.setdefault(k, []).append(v)
            means = {k: stats.fmean(vs) for k, vs in agg.items()}
            infer_keys_preferred = ['enc_p', 'sdp', 'dp', 'lengths_masks', 'generate_path', 'prior_expansion', 'z_sampling', 'flow_reverse', 'decoder']
            present_infer_keys = [k for k in infer_keys_preferred if k in means]
            infer_total = means.get('model_infer_total') or means.get('infer_components_sum') or (sum(means[k] for k in present_infer_keys) if present_infer_keys else None)
            e2e_total = means.get('total')

            print()
            print(f"Per-stage timings (mean over runs) [{label}]:")
            for k in sorted(means.keys()):
                print(f" - {k}: {means[k]:.4f}s")
            if present_infer_keys and infer_total and infer_total > 0:
                print()
                print(f"Model infer breakdown (percent of model_infer_total) [{label}]:")
                for k in sorted(present_infer_keys, key=lambda k: means[k], reverse=True):
                    pct = 100.0 * means[k] / infer_total
                    print(f" - {k}: {means[k]:.4f}s ({pct:.1f}%)")
            e2e_keys_order = ['preprocess', 'model_infer_total', 'infer_components_sum', 'concat', 'write', 'total']
            present_e2e = [k for k in e2e_keys_order if k in means]
            if present_e2e and e2e_total and e2e_total > 0:
                print()
                print(f"End-to-end breakdown (percent of total) [{label}]:")
                for k in present_e2e:
                    pct = 100.0 * means[k] / e2e_total if k != 'total' else 100.0
                    print(f" - {k}: {means[k]:.4f}s ({pct:.1f}%)")

        result = {'mean_time': mean_t, 'median_time': p50_t, 'mean_audio': mean_audio, 'mean_rtf': mean_rtf, 'mean_xrt': mean_xrt,
                  'speaker': speaker_name, 'device': str(device_used)}
        if profile_stages and stages_all:
            # include per-stage means for export
            agg = {}
            for d in stages_all:
                for k, v in d.items():
                    agg.setdefault(k, []).append(v)
            result['stages_means'] = {k: stats.fmean(vs) for k, vs in agg.items()}
        return result

    if not compare_compile:
        model = build_model(language, ckpt_path, device, compile_enabled=True)
        res = run_single_benchmark(model, label='compiled')
        if save_json:
            payload = {'config': {'language': language, 'text': text, 'repeats': repeats, 'warmup': warmup, 'speed': speed, 'seed': seed, 'deterministic': deterministic, 'device': str(device)},
                       'compiled': res}
            with open(save_json, 'w') as f:
                json.dump(payload, f, indent=2)
        return

    # Compare uncompiled vs compiled
    model_nc = build_model(language, ckpt_path, device, compile_enabled=False)
    res_nc = run_single_benchmark(model_nc, label='uncompiled')
    del model_nc
    if torch.cuda.is_available() and 'cuda' in str(device):
        torch.cuda.empty_cache()

    model_c = build_model(language, ckpt_path, device, compile_enabled=True)
    res_c = run_single_benchmark(model_c, label='compiled')

    print()
    print('Comparison (compiled vs uncompiled):')
    try:
        speedup = res_nc['mean_time'] / res_c['mean_time']
        print(f" - mean time speedup: {speedup:.2f}x")
    except Exception:
        pass
    try:
        xrt_gain = res_c['mean_xrt'] / res_nc['mean_xrt']
        print(f" - xRT gain: {xrt_gain:.2f}x")
    except Exception:
        pass

    if save_json:
        payload = {
            'config': {
                'language': language,
                'text': text,
                'repeats': repeats,
                'warmup': warmup,
                'speed': speed,
                'seed': seed,
                'deterministic': deterministic,
                'device': str(device),
            },
            'uncompiled': res_nc,
            'compiled': res_c,
            'speedup_mean_time': (res_nc['mean_time'] / res_c['mean_time']) if res_c['mean_time'] > 0 else None,
            'xrt_gain': (res_c['mean_xrt'] / res_nc['mean_xrt']) if res_nc['mean_xrt'] > 0 else None,
        }
        with open(save_json, 'w') as f:
            json.dump(payload, f, indent=2)


if __name__ == '__main__':
    main()
