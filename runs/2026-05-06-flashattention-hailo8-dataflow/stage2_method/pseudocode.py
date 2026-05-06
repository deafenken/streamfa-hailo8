def streamfa_attention(query_tiles, key_tiles, value_tiles, scale):
    """
    Exact streaming attention with stream-carried online softmax state.
    This is algorithmic pseudocode, not runnable backend code.
    """
    outputs = []
    for q_tile in query_tiles:
        row_max = full(shape=(len(q_tile),), value=-inf)
        row_den = zeros(shape=(len(q_tile),))
        row_out = zeros(shape=(len(q_tile), value_tiles.value_dim))

        for k_tile, v_tile in zip(key_tiles, value_tiles):
            scores = matmul(q_tile, transpose(k_tile)) * scale
            tile_max = rowwise_max(scores)
            new_max = maximum(row_max, tile_max)

            old_scale = exp(row_max - new_max)
            score_scale = exp(scores - expand_rows(new_max))

            new_den = old_scale * row_den + rowwise_sum(score_scale)
            new_out = old_scale[:, None] * row_out + matmul(score_scale, v_tile)

            row_max = new_max
            row_den = new_den
            row_out = new_out

        outputs.append(row_out / row_den[:, None])
    return concat(outputs, axis=0)
