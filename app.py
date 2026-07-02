import os
import streamlit as st
import faiss
import pickle
import torch
import open_clip
import numpy as np

from helper import build_video_index

FAISS_INDEX_FILE = "video_frames.index"
METADATA_FILE = "video_metadata.pkl"

TOP_K = 100

# ====================================
# PAGE
# ====================================

st.set_page_config(
    page_title="AI Video Search",
    layout="wide"
)

st.title(
    "🎥 AI Video Search Engine"
)

# ====================================
# MODEL
# ====================================

@st.cache_resource
def load_model():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, _, _ = (
        open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k"
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            "ViT-B-32"
        )
    )

    model = model.to(device)

    return (
        model,
        tokenizer,
        device
    )


model, tokenizer, device = (
    load_model()
)

# ====================================
# LOAD INDEX
# ====================================

@st.cache_resource
def load_data():

    if (
        not os.path.exists(
            FAISS_INDEX_FILE
        )
        or
        not os.path.exists(
            METADATA_FILE
        )
    ):
        return None, None

    index = faiss.read_index(
        FAISS_INDEX_FILE
    )

    with open(
        METADATA_FILE,
        "rb"
    ) as f:

        metadata = pickle.load(f)

    return (
        index,
        metadata
    )


index, metadata = load_data()

# ====================================
# SESSION STATE
# ====================================

if "video_path" not in st.session_state:
    st.session_state.video_path = None

if "timestamp" not in st.session_state:
    st.session_state.timestamp = 0

if "folder_path" not in st.session_state:
    st.session_state.folder_path = ""

# ====================================
# INDEXING SECTION
# ====================================

st.subheader(
    "📁 Build Video Index"
)

folder_path = st.text_input(
    "Video Folder Path",
    value=st.session_state.folder_path,
    placeholder="D:/Videos"
)

col1, col2 = st.columns(
    [1, 5]
)

with col1:

    if st.button(
        "🚀 Index Videos",
        use_container_width=True
    ):

        if not folder_path.strip():

            st.error(
                "Enter a folder path."
            )

        elif not os.path.exists(
            folder_path
        ):

            st.error(
                "Folder not found."
            )

        else:

            with st.spinner(
                "Building index..."
            ):

                build_video_index(
                    folder_path
                )

            st.session_state.folder_path = (
                folder_path
            )

            st.cache_resource.clear()

            st.success(
                "Indexing completed."
            )

            st.rerun()

with col2:

    st.info(
        f"Current Folder: "
        f"{folder_path}"
    )

# ====================================
# LOAD INDEX AGAIN
# ====================================

index, metadata = load_data()

if index is None:

    st.warning(
        "No index found. Build an index first."
    )

    st.stop()

# ====================================
# REINDEX BUTTON
# ====================================

col1, col2 = st.columns(
    [4, 1]
)

with col2:

    if st.button(
        "🔄 Reindex"
    ):

        if not folder_path:

            st.error(
                "Enter a folder path."
            )

        else:

            with st.spinner(
                "Reindexing..."
            ):

                build_video_index(
                    folder_path
                )

            st.cache_resource.clear()

            st.success(
                "Index updated."
            )

            st.rerun()

# ====================================
# SEARCH SETTINGS
# ====================================

threshold = st.slider(
    "Similarity Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.20,
    step=0.01
)

query = st.text_input(
    "Search Videos"
)

# ====================================
# SEARCH
# ====================================

if query:

    with torch.no_grad():

        text_tokens = (
            tokenizer([query])
            .to(device)
        )

        text_embedding = (
            model.encode_text(
                text_tokens
            )
        )

        text_embedding /= (
            text_embedding.norm(
                dim=-1,
                keepdim=True
            )
        )

    text_embedding = (
        text_embedding
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    scores, indices = (
        index.search(
            text_embedding,
            TOP_K
        )
    )

    video_results = {}

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        if score < threshold:
            continue

        item = metadata[idx]

        video_path = (
            item["video_path"]
        )

        if (
            video_path not in video_results
            or
            score >
            video_results[
                video_path
            ]["score"]
        ):

            video_results[
                video_path
            ] = {

                "score": score,
                "item": item
            }

    final_results = sorted(
        video_results.values(),
        key=lambda x:
            x["score"],
        reverse=True
    )

    st.subheader(
        f"Found {len(final_results)} Videos"
    )

    for row_start in range(
        0,
        len(final_results),
        5
    ):

        cols = st.columns(5)

        for col_idx, result in enumerate(
            final_results[
                row_start:
                row_start + 5
            ]
        ):

            item = result["item"]

            with cols[col_idx]:

                st.image(
                    item["thumbnail"],
                    width=170
                )

                st.caption(
                    item["video_name"]
                )

                st.caption(
                    f"⏱ {item['timestamp']} sec"
                )

                st.caption(
                    f"📺 {item['duration']/60:.1f} min"
                )

                st.caption(
                    f"Score: {result['score']:.3f}"
                )

                if st.button(
                    "▶ Play",
                    key=
                    f"{item['video_name']}"
                    f"{item['timestamp']}"
                ):

                    st.session_state.video_path = (
                        item["video_path"]
                    )

                    st.session_state.timestamp = (
                        int(
                            item["timestamp"]
                        )
                    )

                    st.rerun()

# ====================================
# VIDEO PLAYER
# ====================================

if (
    st.session_state.video_path
    is not None
):

    st.divider()

    st.subheader(
        "Selected Video"
    )

    left, center, right = (
        st.columns(
            [2, 3, 2]
        )
    )

    with center:

        st.video(
            st.session_state.video_path,
            start_time=
            st.session_state.timestamp
        )

        col1, col2 = st.columns(2)

        with col1:
            st.info(
                f"⏱ Start Time: "
                f"{st.session_state.timestamp} sec"
            )

        with col2:
            st.success(
                "📹 Video Loaded"
            )

        st.markdown(
            "**File Path**"
        )

        st.code(
            st.session_state.video_path
        )

