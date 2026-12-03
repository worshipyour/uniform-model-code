from pathlib import Path

patches = {
    "ultralytics/yolo/data/utils.py": [
        (
            "x[1+4+3*17:]",
            "x[5 + nkpt * ndim:]"
        ),
        (
            "lbx[:1+4+3*17]",
            "lbx[:5 + nkpt * ndim]"
        ),
        (
            "lb[:, 5:5+3*17]",
            "lb[:, 5:5 + nkpt * ndim]"
        ),
    ],

    "ultralytics/yolo/v8/segment_pose/val.py": [
        (
            "        self.data['kpt_shape'] = [17, 3]\n"
            "        self.kpt_shape = self.data['kpt_shape']",
            "        self.kpt_shape = self.data['kpt_shape']"
        ),
        (
            "nk = 17 #kpts.shape[1]",
            "nk, ndim = self.kpt_shape #kpts.shape[1]"
        ),
        (
            "pred[:, 6:-17*3]",
            "pred[:, 6:-nk*ndim]"
        ),
        (
            "predn[:, -17*3:].view(npr, nk, -1)",
            "predn[:, -nk*ndim:].reshape(npr, nk, ndim)"
        ),
        (
            "p[:, -17*3:].view(-1, *self.kpt_shape)",
            "p[:, -(self.kpt_shape[0] * self.kpt_shape[1]):]"
            ".reshape(-1, *self.kpt_shape)"
        ),
    ],
}

for filename, replacements in patches.items():
    path = Path(filename)
    original = path.read_text()
    content = original

    for old, new in replacements:
        if old in content:
            content = content.replace(old, new)
        elif new not in content:
            raise RuntimeError(
                f"Cannot find expected code in {filename}:\n{old}"
            )

    if content != original:
        backup = Path(str(path) + ".bak_segpose4")
        if not backup.exists():
            backup.write_text(original)
        path.write_text(content)
        print(f"[PATCHED] {filename}")
    else:
        print(f"[ALREADY PATCHED] {filename}")

print("[DONE] Dynamic keypoint patch completed")
