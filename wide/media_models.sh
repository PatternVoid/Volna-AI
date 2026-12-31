# Source after runtime.sh. Keep each projector on the same revision as its model.
fetch_media_models() {
    local base=https://huggingface.co/LiquidAI repo rev draft_url
    case "$1" in
        vl)
            repo=LFM3-VL-2B-GGUF
            rev=1add221a5ea6c047fcf1eaaf2d247939d7cf8849
            MM_MODEL=LFM3-VL-2B-QAD-Q4_0.gguf
            MM_SHA=621c455376cb96a20891697deb9975c6fb47dd5ea98ed3ad1f3b7e8f24f0b1e6
            MM_PROJ=mmproj-LFM3-VL-2B-F16.gguf
            MM_PROJ_SHA=1d8e6e58eefc093e09d6332f081516e1ddbd5b35cfca7f35463fb270db230b1e ;;
        omni)
            repo=LFM3-Omni-2B-GGUF
            rev=d508b88f08a5b4286f2d2805a6a8d69a0ff44c72
            MM_MODEL=LFM3-Omni-2B-Q4_0.gguf
            MM_SHA=6d2273a383b92dd7c5db0eb4c8dfeae13e805b485a6621c4b391ae179c2b5f28
            MM_PROJ=mmproj-LFM3-Omni-2B-F16.gguf
            MM_PROJ_SHA=361bc95192c7d9156b566fcd4e48930363b78218e493fb1be607456bd51586e3 ;;
        *) die "Choose vl or omni." ;;
    esac
    # The Mac text benchmark has no media input and may use a local target.
    case ${3:-media} in
        media|text-only)
            fetch "$MM_MODEL" "$MM_SHA" "$base/$repo/resolve/$rev/$MM_MODEL" "LFM3 2B"
            if [[ ${3:-media} == media ]]; then
                fetch "$MM_PROJ" "$MM_PROJ_SHA" "$base/$repo/resolve/$rev/$MM_PROJ" "F16"
            fi ;;
        draft-only) [[ ${2:-draft} == draft ]] || die "Specify draft to download the draft model." ;;
        *) die "Unknown download mode for the multimodal model." ;;
    esac
    if [[ ${2:-draft} != draft ]]; then return 0; fi
    if [[ $1 == vl ]]; then
        MM_DRAFT=LFM3-VL-2B-DFlash2-Q4_0.gguf
        MM_DRAFT_SHA=f6df837d96a28440f252450cabc8ba9555300eb86f68231c75ffeac9c596feeb
        draft_url="$base/LFM3-VL-2B-DFlash2-GGUF/resolve/029d22bdaef815fd6ec44e9a6b01521b947a1729/$MM_DRAFT"
    else
        MM_DRAFT=LFM3-Omni-2B-DSpark-lite32K-Paretrix-Balanced.gguf
        MM_DRAFT_SHA=330c5000a26caa1cea0d3d0a44efafc0d223a703786227592b657a7e25e5ff21
        draft_url=https://huggingface.co/Soulfate24/LFM3-Omni-2B-DSpark-Paretrix-GGUF/resolve/8b5de34e80d76ccdeb8996193d01208f7edbce7c/dspark-lite32K-Paretrix-Balanced.gguf
        echo "Omni • community draft model by Soulfate24 • $draft_url"
    fi
    fetch "$MM_DRAFT" "$MM_DRAFT_SHA" "$draft_url" "draft model"
}
