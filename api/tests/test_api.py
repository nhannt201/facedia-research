#!/usr/bin/env python3
"""
Test script cho FaceDia API.
Hỗ trợ test từng ảnh hoặc batch test cả folder.
"""

import os
import sys
import time
import json
import argparse
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = "Apikey detectAcneRandomFace2001VNZ"

# Default test images folder
VOTT_IMAGES = "/mnt/e/FaceDiaLabs/datasets/facedia/VOTT2025/vott-json-export"


def test_health():
    """Test health endpoint."""
    print("Testing /health...")
    resp = requests.get(f"{API_URL}/health", timeout=10)
    print(f"  Status: {resp.status_code}")
    print(f"  Response: {resp.json()}")
    assert resp.status_code == 200
    return resp.json()


def test_wakeup():
    """Test wakeup endpoint."""
    print("\nTesting /wakeUp...")
    resp = requests.post(
        f"{API_URL}/wakeUp",
        headers={"Authorization": API_KEY},
        timeout=30
    )
    print(f"  Status: {resp.status_code}")
    print(f"  Response: {resp.json()}")
    assert resp.status_code == 200
    return resp.json()


def test_config():
    """Test config endpoint."""
    print("\nTesting /config...")
    resp = requests.get(
        f"{API_URL}/config",
        headers={"Authorization": API_KEY},
        timeout=10
    )
    print(f"  Status: {resp.status_code}")
    print(f"  Response: {resp.json()}")
    assert resp.status_code == 200
    return resp.json()


def test_detect_acne(image_path: str, verbose: bool = True) -> dict:
    """Test main detectAcne endpoint."""
    if verbose:
        print(f"\nTesting /detectAcne with {Path(image_path).name}...")
    
    start_time = time.time()
    with open(image_path, "rb") as f:
        files = {"file": (Path(image_path).name, f, "image/jpeg")}
        resp = requests.post(
            f"{API_URL}/detectAcne",
            headers={"Authorization": API_KEY},
            files=files,
            timeout=60
        )
    elapsed = time.time() - start_time
    
    data = resp.json()
    
    if verbose:
        print(f"  Status: {resp.status_code}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  RefId: {data.get('refId', 'N/A')}")
        print(f"  Boxes detected: {len(data.get('details', []))}")
        if data.get('average'):
            avg = data['average']
            # average is list of {type, label, percent}
            if avg and isinstance(avg[0], dict):
                print(f"  Top classifications:")
                for item in avg[:3]:
                    print(f"    - {item.get('label', 'N/A')}: {item.get('percent', 0)*100:.1f}%")
        
        # Show some detection details
        details = data.get('details', [])
        if details and verbose:
            print(f"  Sample detections:")
            for det in details[:3]:
                x1 = det.get('x1', 0)
                y1 = det.get('y1', 0)
                x2 = det.get('x2', 0)
                y2 = det.get('y2', 0)
                print(f"    - Box: ({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f})")
                det_data = det.get('data', [])
                if det_data:
                    top = det_data[0]
                    print(f"      Top: {top.get('label', 'N/A')} ({top.get('percent', 0)*100:.1f}%)")
    
    assert resp.status_code == 200
    return {
        'image': Path(image_path).name,
        'status': resp.status_code,
        'time': elapsed,
        'boxes': len(data.get('details', [])),
        'data': data
    }


def test_unauthorized():
    """Test unauthorized access."""
    print("\nTesting unauthorized access...")
    resp = requests.post(f"{API_URL}/wakeUp", timeout=10)
    print(f"  Status: {resp.status_code} (expected 401)")
    assert resp.status_code == 401


def batch_test(folder: str, limit: int = None, save_results: bool = False):
    """Test multiple images from a folder."""
    folder_path = Path(folder)
    if not folder_path.exists():
        print(f"Error: Folder not found: {folder}")
        return
    
    # Get all jpg/png images
    images = list(folder_path.glob("*.jpg")) + list(folder_path.glob("*.png"))
    if limit:
        images = images[:limit]
    
    print(f"\n{'='*60}")
    print(f"Batch Testing: {len(images)} images from {folder}")
    print(f"{'='*60}")
    
    results = []
    total_boxes = 0
    total_time = 0
    errors = 0
    
    for i, img_path in enumerate(images, 1):
        try:
            print(f"\n[{i}/{len(images)}] Processing {img_path.name}...")
            result = test_detect_acne(str(img_path), verbose=False)
            results.append(result)
            total_boxes += result['boxes']
            total_time += result['time']
            print(f"  ✓ {result['boxes']} boxes in {result['time']:.2f}s")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            errors += 1
            results.append({
                'image': img_path.name,
                'status': 'error',
                'error': str(e)
            })
    
    # Summary
    print(f"\n{'='*60}")
    print("BATCH TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Total images tested: {len(images)}")
    print(f"Successful: {len(images) - errors}")
    print(f"Errors: {errors}")
    print(f"Total boxes detected: {total_boxes}")
    print(f"Average boxes per image: {total_boxes/max(len(images)-errors, 1):.1f}")
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average time per image: {total_time/max(len(images)-errors, 1):.2f}s")
    
    # Distribution of boxes
    box_counts = [r['boxes'] for r in results if isinstance(r.get('boxes'), int)]
    if box_counts:
        print(f"\nBox count distribution:")
        print(f"  Min: {min(box_counts)}")
        print(f"  Max: {max(box_counts)}")
        print(f"  Average: {sum(box_counts)/len(box_counts):.1f}")
    
    # Save results if requested
    if save_results:
        results_file = Path(folder) / "test_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_file}")
    
    return results


def main():
    global API_URL
    
    parser = argparse.ArgumentParser(description="FaceDia API Test Suite")
    parser.add_argument('--api-url', default=API_URL, help='API URL')
    parser.add_argument('--image', '-i', help='Single image to test')
    parser.add_argument('--folder', '-f', default=None, help='Folder with test images')
    parser.add_argument('--limit', '-n', type=int, default=None, help='Limit number of images in batch test')
    parser.add_argument('--save', '-s', action='store_true', help='Save batch test results to JSON')
    parser.add_argument('--skip-basic', action='store_true', help='Skip basic endpoint tests')
    
    args = parser.parse_args()
    
    API_URL = args.api_url
    
    print("=" * 60)
    print("FaceDia API Test Suite")
    print("=" * 60)
    print(f"API URL: {API_URL}")
    print()
    
    try:
        # Basic tests
        if not args.skip_basic:
            test_health()
            test_unauthorized()
            test_wakeup()
            test_config()
        
        # Single image test
        if args.image:
            if os.path.exists(args.image):
                test_detect_acne(args.image)
            else:
                print(f"\nError: Image not found: {args.image}")
                sys.exit(1)
        
        # Batch test
        elif args.folder:
            batch_test(args.folder, limit=args.limit, save_results=args.save)
        
        # Use default VOTT folder if exists and no specific test requested
        elif not args.image and os.path.exists(VOTT_IMAGES):
            print(f"\nFound VOTT images at: {VOTT_IMAGES}")
            response = input("Run batch test with 5 sample images? [Y/n]: ").strip().lower()
            if response != 'n':
                batch_test(VOTT_IMAGES, limit=5, save_results=False)
        
        else:
            print("\nNo image tests run.")
            print("Usage:")
            print("  python test_api.py --image /path/to/image.jpg")
            print("  python test_api.py --folder /path/to/images --limit 10")
            print("  python test_api.py --folder /path/to/images --save")
        
        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\nTest failed: {e}")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print(f"\nError: Cannot connect to {API_URL}")
        print("Make sure the API is running.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
