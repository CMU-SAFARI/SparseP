/**
 * Christina Giannoula
 * cgiannoula: christina.giann@gmail.com
 */

#ifndef _MATRIX_H_
#define _MATRIX_H_

#include <assert.h>
#include <stdio.h>

#include "common.h"
#include "utils.h"

/**
 * @brief COO matrix format 
 */
struct COOMatrix {
    uint32_t nrows;
    uint32_t ncols;
    uint32_t nnz;
    uint32_t *rows;
    struct elem_t *nnzs;
};

/**
 * @brief BDCSR matrix format 
 * 2D-partitioned matrix with variable-sized tiles and CSR on each vertical tile
 */
struct BDCSRMatrix {
    uint32_t nrows;
    uint32_t ncols;
    uint32_t nnz;
    uint32_t npartitions;
    uint32_t horz_partitions;
    uint32_t vert_partitions;
    uint32_t max_tile_width;
    uint32_t *nnzs_per_vert_partition;
    uint32_t *nnzs_per_column;
    uint32_t *vert_tile_widths;
    uint32_t *drowptr;
    uint32_t *dcolind;
    val_dt *dval;
};


/**
 * @brief BDBCSR matrix format 
 * 2D-partitioned matrix with variable-sized tiles and BCSR on each vertical tile
 */
struct BDBCSRMatrix {
    uint32_t nrows;
    uint32_t ncols;
    uint32_t nnz;
    uint32_t npartitions;
    uint32_t horz_partitions;
    uint32_t vert_partitions;
    uint32_t nblocks;
    uint32_t max_tile_width;
    uint32_t *nnzs_per_vert_partition;
    uint32_t *nnzs_per_column;
    uint32_t *blocks_per_vert_partition;
    uint32_t *vert_tile_widths;
    uint32_t *nnz_per_block;  // nnz per block
    uint64_t row_block_size;
    uint64_t col_block_size;
    uint32_t num_block_rows;
    uint32_t num_block_cols;
    uint32_t num_rows_left;
    uint32_t* browptr;  // row pointer
    uint32_t* bcolind;  // column indices
    val_dt* bval;       // nonzeros
};


/**
 * @brief read matrix from input fileName in COO format 
 * @param filename to read matrix (mtx format)
 */
struct COOMatrix *readCOOMatrix(const char* fileName) {
    struct COOMatrix *cooMtx;
    cooMtx = (struct COOMatrix *) malloc(sizeof(struct COOMatrix));
    FILE* fp = fopen(fileName, "r");
    uint32_t rowindx, colindx;
    int32_t val;
    char *line; 
    char *token; 
    line = (char *) malloc(1000 * sizeof(char));
    int done = false;
    int i = 0;

    while(fgets(line, 1000, fp) != NULL){
        token = strtok(line, " ");

        if(token[0] == '%'){
            ;
        } else if (done == false) {
            cooMtx->nrows = atoi(token);
            token = strtok(NULL, " ");
            cooMtx->ncols = atoi(token);
            token = strtok(NULL, " ");
            cooMtx->nnz = atoi(token);
            printf("[INFO] %s: %u Rows, %u Cols, %u NNZs\n", strrchr(fileName, '/')+1, cooMtx->nrows, cooMtx->ncols, cooMtx->nnz);
            if((cooMtx->nrows % (8 / byte_dt)) != 0) { // Padding needed
                cooMtx->nrows += ((8 / byte_dt) - (cooMtx->nrows % (8 / byte_dt)));
            }
            if((cooMtx->ncols % (8 / byte_dt)) != 0) { // Padding needed
                cooMtx->ncols += ((8 / byte_dt) - (cooMtx->ncols % (8 / byte_dt)));
            }

            cooMtx->rows = (uint32_t *) calloc((cooMtx->nrows), sizeof(uint32_t));
            cooMtx->nnzs = (struct elem_t *) calloc((cooMtx->nnz+8), sizeof(struct elem_t));
            done = true;
        } else {
            rowindx = atoi(token);
            token = strtok(NULL, " ");
            colindx = atoi(token);
            token = strtok(NULL, " ");
            val = (val_dt) (rand()%4 + 1);

            cooMtx->nnzs[i].rowind = rowindx - 1; // Convert indexes to start at 0
            cooMtx->nnzs[i].colind = colindx - 1; // Convert indexes to start at 0
            cooMtx->nnzs[i].val = val; 
            i++;
        }
    }

    free(line);
    fclose(fp);
    return cooMtx;
}

/** 
 * brief Comparator for Quicksort
 */
int comparator(void *a, void *b) {
    if (((struct elem_t *)a)->rowind < ((struct elem_t *)b)->rowind) {
        return -1;
    } else if (((struct elem_t *)a)->rowind > ((struct elem_t *)b)->rowind) {
        return 1;
    } else {
        return (((struct elem_t *)a)->colind - ((struct elem_t *)b)->colind);
    }
}

/**
 * @brief Sort CooMatrix
 * @param matrix in COO format
 */
void sortCOOMatrix(struct COOMatrix *cooMtx) {

    qsort(cooMtx->nnzs, cooMtx->nnz, sizeof(struct elem_t), comparator);

    int prev_row = cooMtx->nnzs[0].rowind;
    int cur_nnz = 0;
    for(unsigned int n = 0; n < cooMtx->nnz; n++) {
        if(cooMtx->nnzs[n].rowind == prev_row)
            cur_nnz++;
        else {
            cooMtx->rows[prev_row] = cur_nnz;
            prev_row = cooMtx->nnzs[n].rowind;
            cur_nnz = 1;
        }
    }
    cooMtx->rows[prev_row] = cur_nnz;

    cur_nnz = 0;
    for(unsigned int r = 0; r < cooMtx->nrows; r++) {
        cur_nnz += cooMtx->rows[r];
    }
    assert(cur_nnz == cooMtx->nnz);
}

/**
 * @brief deallocate matrix in COO format 
 * @param matrix in COO format
 */
void freeCOOMatrix(struct COOMatrix *cooMtx) {
    free(cooMtx->rows);
    free(cooMtx->nnzs);
    free(cooMtx);
}

/**
 * @brief find vertical partition index for a column via binary search
 */
static inline uint32_t find_vert_partition(const uint32_t *vert_tile_widths,
                                           uint32_t vert_partitions,
                                           uint32_t colind) {
    uint32_t lo = 0;
    uint32_t hi = vert_partitions;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (vert_tile_widths[mid + 1] <= colind) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/**
 * @brief convert matrix from COO to BDCSR format 
 * @param matrix in COO format
 * @param horz_partitions, vert_partitions
 */
struct BDCSRMatrix *coo2bdcsr(struct COOMatrix *cooMtx, int horz_partitions, int vert_partitions) {

    struct BDCSRMatrix *bdcsrMtx;
    bdcsrMtx = (struct BDCSRMatrix *) malloc(sizeof(struct BDCSRMatrix));

    bdcsrMtx->nrows = cooMtx->nrows;
    bdcsrMtx->ncols = cooMtx->ncols;
    bdcsrMtx->nnz = cooMtx->nnz;

    bdcsrMtx->npartitions = vert_partitions;
    bdcsrMtx->horz_partitions = horz_partitions;
    bdcsrMtx->vert_partitions = vert_partitions;
    bdcsrMtx->max_tile_width = 0;

    // Find nnzs per column
    bdcsrMtx->vert_tile_widths = (uint32_t *) calloc((vert_partitions + 1), sizeof(uint32_t));
    bdcsrMtx->nnzs_per_vert_partition = (uint32_t *) calloc(vert_partitions, sizeof(uint32_t));
    bdcsrMtx->nnzs_per_column = (uint32_t *) calloc((bdcsrMtx->ncols), sizeof(uint32_t));
    for (uint32_t n = 0; n < cooMtx->nnz; n++) {
        bdcsrMtx->nnzs_per_column[cooMtx->nnzs[n].colind]++;        
    }

    uint32_t nnz_per_split = bdcsrMtx->nnz / vert_partitions; 
    uint32_t curr_nnz = 0;
    uint32_t column_start = 0;
    uint32_t split_cnt = 0;
    uint32_t t;

    bdcsrMtx->vert_tile_widths[0] = column_start;
    for (t = 0; t < bdcsrMtx->ncols; t++) {
        curr_nnz += bdcsrMtx->nnzs_per_column[t];
        if (curr_nnz >= nnz_per_split) {
            column_start = t + 1;
            ++split_cnt;
            if (split_cnt <= bdcsrMtx->vert_partitions) {
                bdcsrMtx->vert_tile_widths[split_cnt] = column_start;
                bdcsrMtx->nnzs_per_vert_partition[split_cnt-1] = curr_nnz;
            }
            curr_nnz = 0;
        }
    }

    // Fill the last split with remaining elements
    if (curr_nnz < nnz_per_split && split_cnt <= bdcsrMtx->vert_partitions) {
        bdcsrMtx->vert_tile_widths[++split_cnt] = bdcsrMtx->ncols;
        bdcsrMtx->nnzs_per_vert_partition[split_cnt-1] = curr_nnz;
    }

    // If there are any remaining rows merge them in last partition
    if (split_cnt > bdcsrMtx->vert_partitions) {
        bdcsrMtx->vert_tile_widths[bdcsrMtx->vert_partitions] = bdcsrMtx->ncols;
        bdcsrMtx->nnzs_per_vert_partition[bdcsrMtx->vert_partitions-1] += bdcsrMtx->nnzs_per_vert_partition[split_cnt-1]; 
    }

    // If there are remaining threads create empty partitions
    for (t = split_cnt + 1; t <= bdcsrMtx->vert_partitions; t++) {
        bdcsrMtx->vert_tile_widths[t] = bdcsrMtx->ncols;
        bdcsrMtx->nnzs_per_vert_partition[t-1] = 0;
    }

    // Find maximum width of vertical partitions 
    uint64_t total_nnzs = 0;
    bdcsrMtx->max_tile_width = 0;
    for (t = 0; t < bdcsrMtx->vert_partitions; t++) {
        total_nnzs += bdcsrMtx->nnzs_per_vert_partition[t]; 
        if((bdcsrMtx->vert_tile_widths[t+1] - bdcsrMtx->vert_tile_widths[t]) > bdcsrMtx->max_tile_width)
            bdcsrMtx->max_tile_width = bdcsrMtx->vert_tile_widths[t+1] - bdcsrMtx->vert_tile_widths[t];
    }
    assert(total_nnzs == bdcsrMtx->nnz && "Wrong partitioning");
    assert(bdcsrMtx->vert_tile_widths[vert_partitions] == bdcsrMtx->ncols && "Wrong partitioning");


    // Count nnzs per partition
    uint32_t p_row, p_col, local_col;
    bdcsrMtx->drowptr = (uint32_t *) calloc((bdcsrMtx->nrows + 2) * bdcsrMtx->npartitions, sizeof(uint32_t));
    bdcsrMtx->dcolind = (uint32_t *) malloc((bdcsrMtx->nnz + 2) * sizeof(uint32_t));
    bdcsrMtx->dval = (val_dt *) calloc((bdcsrMtx->nnz + 8),  sizeof(val_dt));

    const uint32_t *vtw = bdcsrMtx->vert_tile_widths;
    const uint32_t vparts = bdcsrMtx->vert_partitions;
    const uint32_t row_stride = bdcsrMtx->nrows + 1;
    p_col = 0;
    for (uint32_t n = 0; n < cooMtx->nnz; n++) {
        p_row = cooMtx->nnzs[n].rowind;
        uint32_t col = cooMtx->nnzs[n].colind;
        if (col < vtw[p_col] || col >= vtw[p_col + 1]) {
            p_col = find_vert_partition(vtw, vparts, col);
        }
        bdcsrMtx->drowptr[p_col * row_stride + p_row]++;
    }

    // Normalize local rowptrs within each partition 
    for (uint32_t p = 0; p < bdcsrMtx->npartitions; p++) {
        uint32_t sumBeforeNextRow = 0;
        for(unsigned int rowIndx = 0; rowIndx < bdcsrMtx->nrows; ++rowIndx) {
            uint32_t sumBeforeRow = sumBeforeNextRow;
            sumBeforeNextRow += bdcsrMtx->drowptr[p * (bdcsrMtx->nrows + 1) + rowIndx];
            bdcsrMtx->drowptr[p * (bdcsrMtx->nrows + 1) + rowIndx] = sumBeforeRow;
        }
        bdcsrMtx->drowptr[p * (bdcsrMtx->nrows + 1) + bdcsrMtx->nrows] = sumBeforeNextRow;
        assert(bdcsrMtx->drowptr[p * (bdcsrMtx->nrows + 1) + bdcsrMtx->nrows] == bdcsrMtx->nnzs_per_vert_partition[p]);
    }

    // Fill nnzs to partitions
    uint64_t *global_nnzs = (uint64_t *) calloc(bdcsrMtx->npartitions, sizeof(uint64_t));
    uint64_t *local_nnzs = (uint64_t *) calloc(bdcsrMtx->npartitions, sizeof(uint64_t));
    total_nnzs = 0;
    for (uint32_t p = 0; p < bdcsrMtx->npartitions; p++) {
        global_nnzs[p] = total_nnzs;
        total_nnzs += bdcsrMtx->nnzs_per_vert_partition[p];
    }

    p_col = 0;
    for (uint64_t n = 0; n < cooMtx->nnz; n++) {
        uint32_t col = cooMtx->nnzs[n].colind;
        if (col < vtw[p_col] || col >= vtw[p_col + 1]) {
            p_col = find_vert_partition(vtw, vparts, col);
        }
        local_col = col - vtw[p_col];
        uint64_t dst = global_nnzs[p_col] + local_nnzs[p_col];
        bdcsrMtx->dcolind[dst] = local_col;
        bdcsrMtx->dval[dst] = cooMtx->nnzs[n].val;
        local_nnzs[p_col]++;
    }

    free(global_nnzs);
    free(local_nnzs);

    return bdcsrMtx;
}

/**
 * @brief deallocate matrix in BDCSR format 
 * @param matrix in BDCSR format
 */ 
void freeBDCSRMatrix(struct BDCSRMatrix *bdcsrMtx) {
    free(bdcsrMtx->nnzs_per_column);
    free(bdcsrMtx->nnzs_per_vert_partition);
    free(bdcsrMtx->vert_tile_widths);
    free(bdcsrMtx->drowptr);
    free(bdcsrMtx->dcolind);
    free(bdcsrMtx->dval);
    free(bdcsrMtx);
}



/**
 * @brief convert matrix from BDCSR to BDBCSR format 
 * @param matrix in BDCSR format
 * @param horz_partitions, vert_partitions, row_block_size, col_block_size
 */
struct BDBCSRMatrix *bdcsr2bdbcsr(struct BDCSRMatrix *bdcsrMtx, uint32_t row_block_size, uint32_t col_block_size) {
    struct BDBCSRMatrix *bdbcsrMtx;
    bdbcsrMtx = (struct BDBCSRMatrix *) malloc(sizeof(struct BDBCSRMatrix));

    uint32_t num_block_rows = (bdcsrMtx->nrows + row_block_size - 1) / row_block_size;
    uint32_t num_block_cols = (bdcsrMtx->max_tile_width + col_block_size - 1) / col_block_size; 
    uint32_t num_rows_left = bdcsrMtx->nrows % row_block_size;

    bdbcsrMtx->nrows = bdcsrMtx->nrows;
    bdbcsrMtx->ncols = bdcsrMtx->ncols;
    bdbcsrMtx->nnz = bdcsrMtx->nnz;
    bdbcsrMtx->npartitions = bdcsrMtx->npartitions; // Equal with vert_partitions
    bdbcsrMtx->horz_partitions = bdcsrMtx->horz_partitions;
    bdbcsrMtx->vert_partitions = bdcsrMtx->vert_partitions;
    bdbcsrMtx->row_block_size = row_block_size; 
    bdbcsrMtx->col_block_size = col_block_size;
    bdbcsrMtx->num_block_rows = num_block_rows;
    bdbcsrMtx->num_block_cols = num_block_cols;
    bdbcsrMtx->num_rows_left = num_rows_left;
    bdbcsrMtx->max_tile_width = bdcsrMtx->max_tile_width; 

    bdbcsrMtx->vert_tile_widths = (uint32_t *) calloc((bdbcsrMtx->vert_partitions + 1), sizeof(uint32_t));
    bdbcsrMtx->nnzs_per_vert_partition = (uint32_t *) calloc(bdbcsrMtx->vert_partitions, sizeof(uint32_t));
    bdbcsrMtx->nnzs_per_column = (uint32_t *) calloc((bdbcsrMtx->ncols), sizeof(uint32_t));

    memcpy(bdbcsrMtx->vert_tile_widths, bdcsrMtx->vert_tile_widths, (bdcsrMtx->vert_partitions + 1) * sizeof(uint32_t));
    memcpy(bdbcsrMtx->nnzs_per_vert_partition, bdcsrMtx->nnzs_per_vert_partition, bdcsrMtx->vert_partitions * sizeof(uint32_t));
    memcpy(bdbcsrMtx->nnzs_per_column, bdcsrMtx->nnzs_per_column, bdcsrMtx->ncols * sizeof(uint32_t));


    uint32_t *bAp;
    uint32_t *bAj;
    val_dt *bAx;

    //tmp variables
    uint32_t *block_stamp;
    uint64_t *block_slot;
    uint32_t *bAp_next;
    uint64_t I, J;
    uint64_t i, j, k, di;

    const bool col_pow2 = (col_block_size > 0) && ((col_block_size & (col_block_size - 1)) == 0);
    uint32_t col_shift = 0;
    if (col_pow2) {
        uint32_t tmp_cbs = col_block_size;
        while (tmp_cbs > 1) {
            tmp_cbs >>= 1;
            col_shift++;
        }
    }
    const uint64_t col_mask = (uint64_t)col_block_size - 1;
    const uint64_t block_elems = (uint64_t)row_block_size * col_block_size;

    bAp = (uint32_t *) malloc(bdbcsrMtx->npartitions * (num_block_rows+2) * sizeof(uint32_t));
    bAp_next = (uint32_t *) malloc(bdbcsrMtx->npartitions * (num_block_rows+2) * sizeof(uint32_t));
    block_stamp = (uint32_t *) calloc(num_block_cols, sizeof(uint32_t));
    bdbcsrMtx->blocks_per_vert_partition = (uint32_t *) calloc(bdbcsrMtx->vert_partitions, sizeof(uint32_t));

    //Phase I: Count the exact number of new blocks to create.
    uint64_t total_nnzs = 0;
    uint64_t total_blocks = 0;
    uint32_t stamp = 1;
    for (uint32_t c = 0; c < bdbcsrMtx->vert_partitions; c++) {

        uint32_t num_blocks = 0;
        uint32_t partition = c;
        uint32_t ptr_offset_bdcsr = c * (bdcsrMtx->nrows + 1);
        uint32_t ptr_offset = c * (num_block_rows + 1);
        const uint32_t *drowptr_part = bdcsrMtx->drowptr + ptr_offset_bdcsr;
        const uint32_t *dcolind_part = bdcsrMtx->dcolind + total_nnzs;

        bAp[ptr_offset] = 0;
        for (I = 0; I < num_block_rows; I++) {
            if (stamp == 0xFFFFFFFFU) {
                memset(block_stamp, 0, num_block_cols * sizeof(uint32_t));
                stamp = 1;
            }
            uint64_t row_start = I * row_block_size;
            uint64_t row_end = (num_rows_left != 0 && I == num_block_rows - 1)
                ? (row_start + num_rows_left)
                : (row_start + row_block_size);
            uint64_t k_start = drowptr_part[row_start];
            uint64_t k_end = drowptr_part[row_end];
            if (col_pow2) {
                for (k = k_start; k < k_end; k++) {
                    J = dcolind_part[k] >> col_shift;
                    if (block_stamp[J] != stamp) {
                        block_stamp[J] = stamp;
                        num_blocks++;
                    }
                }
            } else {
                for (k = k_start; k < k_end; k++) {
                    J = dcolind_part[k] / col_block_size;
                    if (block_stamp[J] != stamp) {
                        block_stamp[J] = stamp;
                        num_blocks++;
                    }
                }
            }
            bAp[ptr_offset + I + 1] = num_blocks;
            stamp++;
        }

        total_nnzs += bdcsrMtx->nnzs_per_vert_partition[partition];
        bdbcsrMtx->blocks_per_vert_partition[partition] = num_blocks;
        total_blocks += num_blocks;
    }


    bdbcsrMtx->nblocks = total_blocks;
    bAj = (uint32_t *) malloc((total_blocks + 1) * sizeof(uint32_t));
    bAx = (val_dt *) calloc(((total_blocks + 1) * row_block_size * col_block_size), sizeof(val_dt));
    block_slot = (uint64_t *) malloc(num_block_cols * sizeof(uint64_t));
    bdbcsrMtx->nnz_per_block = (uint32_t *) calloc(total_blocks, sizeof(uint32_t));
    memcpy(bAp_next, bAp, bdbcsrMtx->npartitions * (num_block_rows+2) * sizeof(uint32_t));

    memset(block_stamp, 0, num_block_cols * sizeof(uint32_t));
    stamp = 1;
    total_nnzs = 0;
    total_blocks = 0;
    for (uint32_t c = 0; c < bdcsrMtx->vert_partitions; c++) {

        uint32_t partition = c;
        uint32_t ptr_offset_bdcsr = c * (bdcsrMtx->nrows + 1);
        uint32_t ptr_offset = c * (num_block_rows + 1);
        const uint32_t *drowptr_part = bdcsrMtx->drowptr + ptr_offset_bdcsr;
        const uint32_t *dcolind_part = bdcsrMtx->dcolind + total_nnzs;
        const val_dt *dval_part = bdcsrMtx->dval + total_nnzs;

        //Phase II: Populate blocks directly in first-encounter order.
        for (I = 0; I < num_block_rows; I++) {
            if (stamp == 0xFFFFFFFFU) {
                memset(block_stamp, 0, num_block_cols * sizeof(uint32_t));
                stamp = 1;
            }
            uint64_t rows_in_block = (num_rows_left != 0 && I == num_block_rows - 1)
                ? num_rows_left
                : row_block_size;
            uint64_t next_slot = bAp_next[ptr_offset + I];
            uint64_t row_base = I * row_block_size;

            for (i = row_base, di = 0; di < rows_in_block; di++, i++) {
                uint64_t k_start = drowptr_part[i];
                uint64_t k_end = drowptr_part[i + 1];
                uint64_t di_off = di * col_block_size;
                if (col_pow2) {
                    for (k = k_start; k < k_end; k++) {
                        j = dcolind_part[k];
                        J = j >> col_shift;
                        uint64_t slot;
                        if (block_stamp[J] != stamp) {
                            block_stamp[J] = stamp;
                            slot = next_slot++;
                            assert(next_slot <= bAp[ptr_offset + I + 1]);
                            bAj[total_blocks + slot] = (uint32_t)J;
                            block_slot[J] = slot;
                        } else {
                            slot = block_slot[J];
                        }
                        bAx[(total_blocks + slot) * block_elems + di_off + (j & col_mask)] = dval_part[k];
                    }
                } else {
                    for (k = k_start; k < k_end; k++) {
                        j = dcolind_part[k];
                        J = j / col_block_size;
                        uint64_t slot;
                        if (block_stamp[J] != stamp) {
                            block_stamp[J] = stamp;
                            slot = next_slot++;
                            assert(next_slot <= bAp[ptr_offset + I + 1]);
                            bAj[total_blocks + slot] = (uint32_t)J;
                            block_slot[J] = slot;
                        } else {
                            slot = block_slot[J];
                        }
                        bAx[(total_blocks + slot) * block_elems + di_off + (j - J * col_block_size)] = dval_part[k];
                    }
                }
            }
            bAp_next[ptr_offset + I] = (uint32_t)next_slot;
            stamp++;
        }

        total_nnzs += bdcsrMtx->nnzs_per_vert_partition[partition];
        total_blocks += bdbcsrMtx->blocks_per_vert_partition[partition];
    }


    free(block_stamp);
    free(block_slot);
    free(bAp_next);

    bdbcsrMtx->browptr = bAp;
    bdbcsrMtx->bcolind = bAj;
    bdbcsrMtx->bval = bAx;

    return bdbcsrMtx;
}

/**
 * @brief count nnz per block in BDBCSR format matrix
 */
void countNNZperBlockBDBCSRMatrix(struct BDBCSRMatrix *A) {
    uint64_t total_nnzs = 0;
    uint64_t total_blocks = 0;
    for (uint32_t c = 0; c < A->vert_partitions; c++) {
        uint32_t ptr_offset = c * (A->num_block_rows + 1);
        for(uint32_t n=0; n<A->num_block_rows; n++) {
            for(uint32_t i=A->browptr[ptr_offset + n]; i< A->browptr[ptr_offset + n+1]; i++){
                //uint32_t j = A->bcolind[total_blocks + i];
                for(uint32_t blr=0; blr < A->row_block_size; blr++){
                    for(uint32_t blc=0; blc < A->col_block_size; blc++) {
                        if (A->bval[(total_blocks + i) * A->row_block_size * A->col_block_size + blr * A->col_block_size + blc] != 0){
                            A->nnz_per_block[total_blocks + i]++;
                            total_nnzs++;
                        }
                    }
                }
            }
        }

        total_blocks += A->blocks_per_vert_partition[c];
    }
    assert(total_nnzs == A->nnz && "#nnzs do not match!");

    total_nnzs = 0;
    for(uint32_t b = 0; b < A->nblocks; b++) {
        total_nnzs += A->nnz_per_block[b];
    }
    assert(total_nnzs == A->nnz && "#nnzs do not match!");
}


/**
 * @brief deallocate matrix in BDBCSR format 
 * @param matrix in BDBCSR format
 */ 
void freeBDBCSRMatrix(struct BDBCSRMatrix *bdbcsrMtx) {
    free(bdbcsrMtx->vert_tile_widths);
    free(bdbcsrMtx->nnzs_per_column);
    free(bdbcsrMtx->nnzs_per_vert_partition);
    free(bdbcsrMtx->blocks_per_vert_partition);
    free(bdbcsrMtx->nnz_per_block);
    free(bdbcsrMtx->browptr);
    free(bdbcsrMtx->bcolind);
    free(bdbcsrMtx->bval);
    free(bdbcsrMtx);
}



#endif
