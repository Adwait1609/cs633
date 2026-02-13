#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

/**
 * Assignment 1: MPI Data Exchange with D1 and D2 neighbors
 * * Logic Overview:
 * 1. Initialize data.
 * 2. Loop T times:
 * - Phase 1: Communicate with D1 neighbor (Send -> Receive processed data).
 * - Phase 2: Communicate with D2 neighbor (Send -> Receive processed data).
 * - Phase 3: Update local buffers based on received data.
 * 3. After T loops, compute local maximums of the FINAL updated buffers.
 * 4. Rank 0 gathers all max values and prints the global maximums.
 * * Deadlock Prevention:
 * Uses a "Block Parity" scheme. Processes are divided into blocks of size D.
 * - Step A: Even blocks Send, Odd blocks Receive.
 * - Step B: Odd blocks Send, Even blocks Receive.
 */

// Function Prototypes
void initialize_data(double *data, int M, int seed, int rank);
void compute_D1_square(double *recv_buf, double *send_buf, int M);
void compute_D2_log(double *recv_buf, double *send_buf, int M);
void update_D1_buffer(double *recv_data, double *next_send_data, int M);
void update_D2_buffer(double *recv_data, double *next_send_data, int M);
double find_max(double *data, int M);

int main(int argc, char *argv[]) {
    int rank, P;
    int M, D1, D2, T, seed;
    double start_time, end_time;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // 1. Argument Parsing & Validation
    if (argc != 6) {
        if (rank == 0) fprintf(stderr, "Usage: %s M D1 D2 T seed\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    M = atoi(argv[1]);
    D1 = atoi(argv[2]);
    D2 = atoi(argv[3]);
    T = atoi(argv[4]);
    seed = atoi(argv[5]);

    if (D1 <= 0 || D2 <= D1) {
        if (rank == 0) fprintf(stderr, "Error: Requirement D1 > 0 and D2 > D1 failed.\n");
        MPI_Finalize();
        return 1;
    }

    // 2. Determine Roles
    // A rank is a sender if its target exists within P
    int is_D1_sender = (rank + D1 < P);
    int is_D2_sender = (rank + D2 < P);
    // A rank is a receiver if a source exists that would send to it
    int is_D1_receiver = (rank - D1 >= 0);
    int is_D2_receiver = (rank - D2 >= 0);

    // 3. Memory Allocation
    // Buffers for the "Sender" role (Client)
    double *send_buffer_D1 = (double *)malloc(M * sizeof(double));
    double *send_buffer_D2 = (double *)malloc(M * sizeof(double));
    double *recv_result_D1 = (double *)malloc(M * sizeof(double)); // Result from neighbor D1
    double *recv_result_D2 = (double *)malloc(M * sizeof(double)); // Result from neighbor D2

    // Buffers for the "Receiver" role (Server/Worker)
    double *worker_recv_buf = (double *)malloc(M * sizeof(double));
    double *worker_send_buf = (double *)malloc(M * sizeof(double));

    // 4. Initialization
    // Note: Initial data is same for both D1 and D2 streams
    initialize_data(send_buffer_D1, M, seed, rank);
    // Copy initial data to D2 buffer as well
    for(int i=0; i<M; i++) {
        send_buffer_D2[i] = send_buffer_D1[i];
    }

    // Barrier to ensure all processes start timing together
    MPI_Barrier(MPI_COMM_WORLD);
    start_time = MPI_Wtime();

    // 5. Main Loop
    for (int iter = 0; iter < T; iter++) {
        
        // --- PHASE 1: D1 Communication (Sequential to prevent D1/D2 overlap) ---
        // Block Parity Logic: ranks in block k=rank/D1 communicate with block k+1
        int block_id_d1 = rank / D1;
        int d1_parity = block_id_d1 % 2;

        // Sub-phase A: Even Blocks Send, Odd Blocks Receive
        if (d1_parity == 0) {
            if (is_D1_sender) {
                MPI_Send(send_buffer_D1, M, MPI_DOUBLE, rank + D1, 100, MPI_COMM_WORLD);
                MPI_Recv(recv_result_D1, M, MPI_DOUBLE, rank + D1, 101, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        } else {
            if (is_D1_receiver) {
                MPI_Recv(worker_recv_buf, M, MPI_DOUBLE, rank - D1, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                compute_D1_square(worker_recv_buf, worker_send_buf, M);
                MPI_Send(worker_send_buf, M, MPI_DOUBLE, rank - D1, 101, MPI_COMM_WORLD);
            }
        }

        // Sub-phase B: Odd Blocks Send, Even Blocks Receive
        if (d1_parity == 1) {
            if (is_D1_sender) {
                MPI_Send(send_buffer_D1, M, MPI_DOUBLE, rank + D1, 102, MPI_COMM_WORLD);
                MPI_Recv(recv_result_D1, M, MPI_DOUBLE, rank + D1, 103, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        } else {
            if (is_D1_receiver) {
                MPI_Recv(worker_recv_buf, M, MPI_DOUBLE, rank - D1, 102, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                compute_D1_square(worker_recv_buf, worker_send_buf, M);
                MPI_Send(worker_send_buf, M, MPI_DOUBLE, rank - D1, 103, MPI_COMM_WORLD);
            }
        }

        // --- PHASE 2: D2 Communication ---
        // Same logic, but based on D2 blocks
        int block_id_d2 = rank / D2;
        int d2_parity = block_id_d2 % 2;

        // Sub-phase A: Even Blocks Send, Odd Blocks Receive
        if (d2_parity == 0) {
            if (is_D2_sender) {
                MPI_Send(send_buffer_D2, M, MPI_DOUBLE, rank + D2, 200, MPI_COMM_WORLD);
                MPI_Recv(recv_result_D2, M, MPI_DOUBLE, rank + D2, 201, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        } else {
            if (is_D2_receiver) {
                MPI_Recv(worker_recv_buf, M, MPI_DOUBLE, rank - D2, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                compute_D2_log(worker_recv_buf, worker_send_buf, M);
                MPI_Send(worker_send_buf, M, MPI_DOUBLE, rank - D2, 201, MPI_COMM_WORLD);
            }
        }

        // Sub-phase B: Odd Blocks Send, Even Blocks Receive
        if (d2_parity == 1) {
            if (is_D2_sender) {
                MPI_Send(send_buffer_D2, M, MPI_DOUBLE, rank + D2, 202, MPI_COMM_WORLD);
                MPI_Recv(recv_result_D2, M, MPI_DOUBLE, rank + D2, 203, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        } else {
            if (is_D2_receiver) {
                MPI_Recv(worker_recv_buf, M, MPI_DOUBLE, rank - D2, 202, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                compute_D2_log(worker_recv_buf, worker_send_buf, M);
                MPI_Send(worker_send_buf, M, MPI_DOUBLE, rank - D2, 203, MPI_COMM_WORLD);
            }
        }

        // --- PHASE 3: Update Local Buffers ---
        if (is_D1_sender) {
            update_D1_buffer(recv_result_D1, send_buffer_D1, M);
        }
        if (is_D2_sender) {
            update_D2_buffer(recv_result_D2, send_buffer_D2, M);
        }
    } // End of T loop

    // 6. Final Calculation
    // Find local maximums on the UPDATED buffers
    double my_max_D1 = 0.0;
    double my_max_D2 = 0.0;

    // Only compute max if this rank was a valid sender for that distance
    if (is_D1_sender) {
        my_max_D1 = find_max(send_buffer_D1, M);
    }
    if (is_D2_sender) {
        my_max_D2 = find_max(send_buffer_D2, M);
    }

    // 7. Gather Results at Rank 0
    double global_max_D1 = 0.0;
    double global_max_D2 = 0.0;

    // Manual Reduction to handle "valid sender" logic strictly
    if (rank == 0) {
        global_max_D1 = my_max_D1; // Initialize with Rank 0's data (if valid)
        global_max_D2 = my_max_D2;

        // If Rank 0 wasn't a valid sender (unlikely unless D > P), handle that
        if (!is_D1_sender) global_max_D1 = -1.0; // Placeholder
        if (!is_D2_sender) global_max_D2 = -1.0;

        for (int r = 1; r < P; r++) {
            double incoming_max_D1, incoming_max_D2;
            
            // Check if rank 'r' was a valid sender for D1
            if (r + D1 < P) {
                MPI_Recv(&incoming_max_D1, 1, MPI_DOUBLE, r, 901, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (global_max_D1 == -1.0 || incoming_max_D1 > global_max_D1) {
                    global_max_D1 = incoming_max_D1;
                }
            }
            
            // Check if rank 'r' was a valid sender for D2
            if (r + D2 < P) {
                MPI_Recv(&incoming_max_D2, 1, MPI_DOUBLE, r, 902, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (global_max_D2 == -1.0 || incoming_max_D2 > global_max_D2) {
                    global_max_D2 = incoming_max_D2;
                }
            }
        }
        
        end_time = MPI_Wtime();
        
        // 8. Print Result (Strict Format)
        printf("%.6f %.6f %.6f\n", global_max_D1, global_max_D2, end_time - start_time);

    } else {
        // Worker ranks send their data to Rank 0
        if (is_D1_sender) {
            MPI_Send(&my_max_D1, 1, MPI_DOUBLE, 0, 901, MPI_COMM_WORLD);
        }
        if (is_D2_sender) {
            MPI_Send(&my_max_D2, 1, MPI_DOUBLE, 0, 902, MPI_COMM_WORLD);
        }
    }

    // 9. Cleanup
    free(send_buffer_D1);
    free(send_buffer_D2);
    free(recv_result_D1);
    free(recv_result_D2);
    free(worker_recv_buf);
    free(worker_send_buf);

    MPI_Finalize();
    return 0;
}

// --- Helper Functions ---

void initialize_data(double *data, int M, int seed, int rank) {
    srand(seed);
    for (int i = 0; i < M; i++) {
        data[i] = (double)rand() * (rank + 1) / 10000.0;
    }
}

// Receiver D1: Square operation
void compute_D1_square(double *recv_buf, double *send_buf, int M) {
    for (int i = 0; i < M; i++) {
        send_buf[i] = recv_buf[i] * recv_buf[i];
    }
}

// Receiver D2: Log operation
void compute_D2_log(double *recv_buf, double *send_buf, int M) {
    for (int i = 0; i < M; i++) {
        // Safety check to avoid log(0) or log(negative)
        if (recv_buf[i] > 0)
            send_buf[i] = log(recv_buf[i]);
        else
            send_buf[i] = 0.0; // Should not happen given init formula, but safety first
    }
}

// Sender D1 Update: Modulo logic
void update_D1_buffer(double *recv_data, double *next_send_data, int M) {
    for (int i = 0; i < M; i++) {
        // Cast to unsigned long long for modulo
        unsigned long long temp_int = (unsigned long long)recv_data[i];
        next_send_data[i] = (double)(temp_int % 100000);
    }
}

// Sender D2 Update: Multiply logic
void update_D2_buffer(double *recv_data, double *next_send_data, int M) {
    for (int i = 0; i < M; i++) {
        next_send_data[i] = recv_data[i] * 100000.0;
    }
}

double find_max(double *data, int M) {
    double max_val = data[0];
    for (int i = 1; i < M; i++) {
        if (data[i] > max_val) {
            max_val = data[i];
        }
    }
    return max_val;
}
