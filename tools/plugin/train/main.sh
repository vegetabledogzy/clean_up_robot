#!/bin/bash
# Train plugin - 根据环境变量更新 robot_vacuum 可用地图配置

set +e

GAME_CONFIG_FILE="/data/projects/kaiwu_arena/environments/robot_vacuum/conf/game.yaml"
ENV_KEY="KAIWU_TRAIN_MAP_CODES"

log() {
    local msg="$1"

    if type log_info >/dev/null 2>&1; then
        log_info "$msg"
    else
        echo "[train-plugin] ${msg}"
    fi
}

parse_map_codes_to_yaml_list() {
    local raw="$1"

    raw="${raw//[[:space:]]/}"
    if [ -z "$raw" ]; then
        return 1
    fi

    local -a parts=()
    local -a maps=()
    local part

    IFS="," read -r -a parts <<<"$raw"

    for part in "${parts[@]}"; do
        if [ -z "$part" ]; then
            return 1
        fi

        if [[ ! "$part" =~ ^[0-9]+$ ]]; then
            return 1
        fi

        maps+=("$part")
    done

    if [ "${#maps[@]}" -eq 0 ]; then
        return 1
    fi

    local yaml_list="[${maps[0]}"
    local i
    for ((i = 1; i < ${#maps[@]}; i++)); do
        yaml_list+=", ${maps[i]}"
    done
    yaml_list+="]"

    echo "$yaml_list"
    return 0
}

update_available_maps() {
    local config_file="$1"
    local yaml_list="$2"

    if [ ! -f "$config_file" ]; then
        log "配置文件不存在，跳过更新：${config_file}"
        return 0
    fi

    if grep -qE "^[[:space:]]*available_maps:" "$config_file" 2>/dev/null; then
        if sed -i -E "s|^([[:space:]]*)available_maps:.*$|\\1available_maps: ${yaml_list}|g" "$config_file" 2>/dev/null; then
            log "✓ 已更新 available_maps 为 ${yaml_list}"
            return 0
        fi

        log "✗ 更新 available_maps 失败，但继续执行"
        return 0
    fi

    if printf "\navailable_maps: %s\n" "$yaml_list" >>"$config_file" 2>/dev/null; then
        log "✓ 已追加 available_maps 为 ${yaml_list}"
        return 0
    fi

    log "✗ 追加 available_maps 失败，但继续执行"
    return 0
}

main() {
    local raw_codes="${KAIWU_TRAIN_MAP_CODES:-}"

    if [ -z "$raw_codes" ]; then
        log "未设置环境变量 ${ENV_KEY}，不修改 available_maps"
        return 0
    fi

    log "检测到环境变量 ${ENV_KEY}=${raw_codes}"

    local yaml_list
    yaml_list="$(parse_map_codes_to_yaml_list "$raw_codes")"
    if [ $? -ne 0 ] || [ -z "$yaml_list" ]; then
        log "环境变量 ${ENV_KEY} 格式非法，期望形如 1,2,3（仅数字逗号分隔），跳过修改"
        return 0
    fi

    log "解析 ${ENV_KEY} -> ${yaml_list}，准备更新 ${GAME_CONFIG_FILE}"
    update_available_maps "$GAME_CONFIG_FILE" "$yaml_list"

    log "Train plugin 执行完成"
    return 0
}

main "$@" || true
