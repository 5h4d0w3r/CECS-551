import os
import sys


def check_image_count(root_path, expected=100):
    """Check that every digit-named clip folder under root_path holds exactly `expected` images."""
    # 이미지 확장자 목록
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}
    problems = 0
    n_checked = 0

    if not os.path.isdir(root_path):
        print(f"ERROR: {root_path} is not a folder - nothing was checked.")
        return 1

    # 모든 하위 디렉토리 순회
    for dirpath, dirnames, filenames in os.walk(root_path):
        # 숫자로만 이루어진 폴더명을 가진 최하위 폴더 확인
        if os.path.basename(dirpath).isdigit():
            n_checked += 1
            # 이미지 파일 수 계산
            image_count = sum(1 for f in filenames if os.path.splitext(f)[1].lower() in image_extensions)

            # 결과 출력
            if image_count != expected:
                print(f"Warning: {dirpath} contains {image_count} images (expected {expected})")
                problems += 1

    if n_checked == 0:
        print(f"ERROR: no digit-named clip folders found under {root_path} - nothing was checked.")
        return 1
    if problems == 0:
        print(f"OK: all {n_checked} clip folders contain {expected} images")
    else:
        print(f"{problems} of {n_checked} clip folders have a wrong image count")
    print()
    return problems


if __name__ == '__main__':
    # Usage: python taa/_taa_tools/DAD_frame_check.py ./taa/data/DAD/frames
    root = sys.argv[1] if len(sys.argv) > 1 else './taa/data/DAD/frames'
    sys.exit(1 if check_image_count(root) else 0)
