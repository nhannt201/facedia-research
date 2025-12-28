#!/usr/bin/env python3
"""Utility to POST an image to the demo API predict/upload endpoints.

Usage examples:
  python scripts/test_predict_api.py --image training/yolov8m_aug_150ep/train_batch0.jpg --endpoint predict --conf 0.01 --debug
  python scripts/test_predict_api.py --image training/yolov8m_aug_150ep/train_batch0.jpg --endpoint upload

The script tries to call a live server at --url (default http://127.0.0.1:8000). If the server is unreachable
it falls back to calling the local FastAPI `app` via TestClient, so you can run it even without uvicorn.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import httpx


def post_to_server(url: str, endpoint: str, image_path: Path, conf: float, debug: bool):
    url = url.rstrip('/') + f"/api/{endpoint}"
    params = {}
    if conf is not None:
        params['conf'] = str(conf)
    if debug:
        params['debug'] = 'true'
    files = {'file': (image_path.name, image_path.open('rb'), 'image/jpeg')}
    with httpx.Client(timeout=30.0) as client:
        r = client.post(url, params=params, files=files)
        r.raise_for_status()
        return r.json()


def call_via_testclient(endpoint: str, image_path: Path, conf: float, debug: bool):
    # fallback: import the app and call using TestClient. Ensure project root is on sys.path.
    try:
        # add both repo root and 'docker' folder parent to sys.path
        project_root = Path(__file__).resolve().parents[3]
        docker_folder = Path(__file__).resolve().parents[2]
        for p in (str(project_root), str(docker_folder)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from fastapi.testclient import TestClient
        from docker.api.app import app
    except Exception as e:
        raise RuntimeError('TestClient fallback not available: ' + str(e))
    client = TestClient(app)
    params = {}
    if conf is not None:
        params['conf'] = conf
    if debug:
        params['debug'] = True
    with image_path.open('rb') as f:
        files = {'file': (image_path.name, f, 'image/jpeg')}
        r = client.post(f'/api/{endpoint}', params=params, files=files)
        return r.json()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8000', help='Base URL of running API')
    p.add_argument('--image', required=True, help='Path to image file to send')
    p.add_argument('--endpoint', choices=('predict', 'upload'), default='predict')
    p.add_argument('--conf', type=float, default=0.25, help='Confidence threshold (float)')
    p.add_argument('--debug', action='store_true', help='Request debug output (diagnostics)')
    args = p.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print('Image not found:', image_path)
        sys.exit(2)

    # Try server first
    try:
        print(f'Trying live server at {args.url}...')
        out = post_to_server(args.url, args.endpoint, image_path, args.conf, args.debug)
    except Exception as e:
        print('Live server request failed:', e)
        print('Falling back to local TestClient call...')
        try:
            out = call_via_testclient(args.endpoint, image_path, args.conf, args.debug)
        except Exception as e2:
            print('TestClient call also failed:', e2)
            sys.exit(1)

    print('\nResponse JSON:')
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
