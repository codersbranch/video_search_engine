import os
import cv2
import faiss
import pickle
import pathlib
import numpy as np
import torch
import open_clip

from PIL import Image
from tqdm import tqdm

# ====================================================
# CONFIG
# ====================================================

VIDEO_FOLDER = r"D:\Channel\Code\videosearch\videos"

THUMBNAIL_FOLDER = "thumbnails"

FAISS_INDEX_FILE = "video_frames.index"

METADATA_FILE = "video_metadata.pkl"

FRAME_INTERVAL_SEC = 2

# ====================================================
# LOAD OPENCLIP ONCE
# ====================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"Using device: {device}")

model, _, preprocess = (
    open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k"
    )
)

model = model.to(device)
model.eval()


def build_video_index(video_folder):

    print("Starting video indexing...")

    # =====================================
    # CREATE FOLDERS
    # =====================================

    os.makedirs(
        THUMBNAIL_FOLDER,
        exist_ok=True
    )

    # =====================================
    # FIND VIDEOS
    # =====================================

    video_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".wmv",
        ".flv"
    }

    videos = []

    for file in pathlib.Path(
    video_folder
    ).rglob("*"):

        if (
            file.suffix.lower()
            in video_extensions
        ):
            videos.append(file)

    print(
        f"Found {len(videos)} videos"
    )

    # =====================================
    # STORAGE
    # =====================================

    all_embeddings = []
    metadata = []

    # =====================================
    # PROCESS VIDEOS
    # =====================================

    for video_path in tqdm(videos):

        cap = cv2.VideoCapture(
            str(video_path)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps == 0:

            cap.release()
            continue

        total_frames = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        duration = (
            total_frames / fps
        )

        frame_step = int(
            fps * FRAME_INTERVAL_SEC
        )

        frame_index = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_index % frame_step == 0:

                timestamp = (
                    frame_index / fps
                )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(
                    rgb
                )

                image_tensor = (
                    preprocess(image)
                    .unsqueeze(0)
                    .to(device)
                )

                with torch.no_grad():

                    embedding = (
                        model.encode_image(
                            image_tensor
                        )
                    )

                    embedding /= (
                        embedding.norm(
                            dim=-1,
                            keepdim=True
                        )
                    )

                embedding = (
                    embedding.cpu()
                    .numpy()[0]
                    .astype(np.float32)
                )

                # ---------------------
                # Thumbnail
                # ---------------------

                thumb_name = (
                    f"{video_path.stem}"
                    f"_{int(timestamp)}.jpg"
                )

                thumb_path = os.path.join(
                    THUMBNAIL_FOLDER,
                    thumb_name
                )

                cv2.imwrite(
                    thumb_path,
                    frame
                )

                # ---------------------
                # Store
                # ---------------------

                all_embeddings.append(
                    embedding
                )

                metadata.append(
                    {
                        "video_path":
                        str(video_path),

                        "video_name":
                        video_path.name,

                        "timestamp":
                        round(
                            timestamp,
                            2
                        ),

                        "duration":
                        round(
                            duration,
                            2
                        ),

                        "thumbnail":
                        thumb_path
                    }
                )

            frame_index += 1

        cap.release()

    # =====================================
    # CREATE FAISS
    # =====================================

    all_embeddings = np.array(
        all_embeddings,
        dtype=np.float32
    )

    if len(all_embeddings) == 0:

        print(
            "No embeddings generated."
        )

        return

    dimension = (
        all_embeddings.shape[1]
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        all_embeddings
    )

    # =====================================
    # SAVE
    # =====================================

    faiss.write_index(
        index,
        FAISS_INDEX_FILE
    )

    with open(
        METADATA_FILE,
        "wb"
    ) as f:

        pickle.dump(
            metadata,
            f
        )

    print("\nDone!")

    print(
        f"Frames indexed : "
        f"{len(metadata)}"
    )

    print(
        f"FAISS file     : "
        f"{FAISS_INDEX_FILE}"
    )

    print(
        f"Metadata file  : "
        f"{METADATA_FILE}"
    )

    print(
        f"Thumbnails     : "
        f"{THUMBNAIL_FOLDER}"
    )


if __name__ == "__main__":

    build_video_index(VIDEO_FOLDER)