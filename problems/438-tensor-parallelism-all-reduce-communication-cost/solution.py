def tensor_parallel_allreduce_cost(
    hidden_size: int,
    sequence_length: int,
    batch_size: int,
    num_gpus: int,
    num_layers: int,
    bytes_per_element: int = 2,
    bandwidth_gb_per_sec: float = 300.0,
    allreduces_per_layer: int = 2
) -> dict:
    """
    Calculate the all-reduce communication cost for tensor parallelism.

    Args:
        hidden_size: Hidden dimension of the model
        sequence_length: Sequence length
        batch_size: Micro-batch size per GPU
        num_gpus: Number of GPUs in tensor parallel group
        num_layers: Number of transformer layers
        bytes_per_element: Bytes per element (2 for FP16, 4 for FP32)
        bandwidth_gb_per_sec: Interconnect bandwidth in GB/s
        allreduces_per_layer: Number of all-reduce ops per layer (forward pass)

    Returns:
        Dictionary with communication cost analysis
    """
    # 1. How big is the activation tensor, in bytes?
    num_elements = batch_size * sequence_length * hidden_size
    message_size_bytes = num_elements * bytes_per_element

    # 2. How much each gup actualy have to send and recieve to perform one all-reduce ?
    P = num_gpus
    comm_volume_per_allreduce = 2 * (P - 1)/P * message_size_bytes

    # 3. How much total data moves accross the entire model
    total_comm_volume = comm_volume_per_allreduce * num_layers * allreduces_per_layer

    # 4. Time taken based on how fast the gpu network connection is?
    bandwidth_bytes_per_sec = bandwidth_gb_per_sec * 1e9 # GB/s to bytes/s
    total_comm_time_ms =  (total_comm_volume / bandwidth_bytes_per_sec) * 1000 # sec to ms
    
    return {
        'message_size_bytes': int(message_size_bytes),
        'comm_volume_per_allreduce_bytes': round(comm_volume_per_allreduce, 4),
        'total_comm_volume_bytes': round(total_comm_volume, 4),
        'total_comm_time_ms': round(total_comm_time_ms, 4)
    }


result = tensor_parallel_allreduce_cost(hidden_size=512, sequence_length=128, batch_size=1, num_gpus=2, num_layers=1, bytes_per_element=2, bandwidth_gb_per_sec=100.0, allreduces_per_layer=2)
print(result)