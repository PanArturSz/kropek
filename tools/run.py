#!/usr/bin/env python3
"""Run one service with project-local configuration. Never reads a home .env."""
import os
import sys
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
SAFE_ENV = {'PATH', 'HOME', 'USER', 'TMPDIR', 'LANG', 'LC_ALL', 'SSL_CERT_FILE', 'SSL_CERT_DIR',
            'SYSTEMROOT', 'DYLD_FALLBACK_LIBRARY_PATH', 'HF_HOME'}
PREFIXES = ('LILTOKEN_', 'STACKCHAN_', 'MCP_HTTP_', 'VISION_', 'COMPOSIO_', 'LUDZIK_')
KEYS = {'ANTHROPIC_API_KEY', 'FISH_AUDIO_API_KEY', 'FIRECRAWL_API_KEY', 'GOOGLE_ACCESS_TOKEN',
        'GOOGLE_API_KEY', 'STRIPE_SECRET_KEY', 'GUMROAD_ACCESS_TOKEN', 'YOUTUBE_ACCESS_TOKEN', 'HOST', 'WS_PORT', 'CAPTURE_PORT',
        'OPENAI_API_KEY', 'CLAUDE_CODE_OAUTH_TOKEN', 'STT_ENGINE', 'TTS_ENGINE'}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('gateway', 'brain', 'doctor'):
        raise SystemExit('Usage: python tools/run.py gateway|brain|doctor')
    # No interpolation: values cannot expand or import unrelated shell secrets.
    local = {k: v for k, v in dotenv_values(ROOT / '.env', interpolate=False).items() if v is not None}
    accepted = lambda key: key in KEYS or key.startswith(PREFIXES)
    env = {k: v for k, v in os.environ.items() if k in SAFE_ENV or accepted(k)}
    env.update({k: v for k, v in local.items() if accepted(k)})
    # Claude runs on this computer's Claude Code sign-in (subscription). An API
    # key would take precedence over it, so it is never passed on.
    env.pop('ANTHROPIC_API_KEY', None)
    if not env.get('CLAUDE_CODE_OAUTH_TOKEN'):
        env.pop('CLAUDE_CODE_OAUTH_TOKEN', None)
    stt = (env.get('STT_ENGINE') or 'openai').lower()
    tts = (env.get('TTS_ENGINE') or 'openai').lower()
    if stt not in ('openai', 'local') or tts not in ('openai', 'piper', 'fish'):
        raise SystemExit('STT_ENGINE must be openai|local and TTS_ENGINE openai|piper|fish.')
    env['STT_ENGINE'], env['TTS_ENGINE'] = stt, tts
    needs = {'STACKCHAN_TOKEN'}
    if 'openai' in (stt, tts):
        needs.add('OPENAI_API_KEY')
    if tts == 'fish':
        needs |= {'FISH_AUDIO_API_KEY', 'STACKCHAN_FISH_VOICE_OWNER'}
    if mode == 'doctor':
        print(f'STT_ENGINE={stt} TTS_ENGINE={tts}')
        for key in sorted(needs | {'OPENAI_API_KEY', 'CLAUDE_CODE_OAUTH_TOKEN'}):
            state = 'configured' if env.get(key) else ('MISSING' if key in needs else 'not set (optional)')
            print(f'{key} {state}')
        print('ANTHROPIC_API_KEY ' + ('present in .env but ignored' if local.get('ANTHROPIC_API_KEY') else 'not used (subscription sign-in)'))
        print('Upstream source ' + ('present' if (ROOT / 'src/gateway').is_dir() else 'missing'))
        return
    if len(env.get('STACKCHAN_TOKEN', '')) < 32:
        raise SystemExit('Create a strong device token with python tools/configure.py first.')
    missing = sorted(k for k in needs if not env.get(k))
    if missing:
        raise SystemExit('Missing in .env: ' + ', '.join(missing) + ' (or switch STT_ENGINE/TTS_ENGINE to local/piper).')
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    env['PYTHONPATH'] = str(ROOT / 'src/gateway')
    # Ludzik: push-to-talk on BOOT, no always-on ears and no wake phrase.
    env.update({'STACKCHAN_TTS_ENGINE': tts, 'STACKCHAN_AUDIO_HOOK_MODE': 'ludzik',
                'STACKCHAN_AUDIO_HOOK_URL': 'http://127.0.0.1:8771/capture',
                'STACKCHAN_EVENTS_HOOK_URL': 'http://127.0.0.1:8771/event',
                'STACKCHAN_EARS': '0', 'STACKCHAN_LISTEN_GATE': '0'})
    os.chdir(ROOT)
    command = [sys.executable, str(ROOT / 'brain/ludzik.py')] if mode == 'brain' else [str(Path(sys.executable).parent / 'stackchan-mcp'), 'serve', '--transport', 'streamable-http']
    os.execve(command[0], command, env)


if __name__ == '__main__':
    main()
