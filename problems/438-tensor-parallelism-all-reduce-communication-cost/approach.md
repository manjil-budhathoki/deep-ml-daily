# Tensor Parallelism All-Reduce Communication Cost

We are asked to build a calculator whose job is to calculate the communication 
cost that occurs when one big task is split across multiple GPUs — specifically, 
during **all-reduce**, when the partial results on multiple GPUs need to talk to 
each other and combine.

Sending data from one GPU to another takes much more time than computation. 
During all-reduce, we have to pay a cost called **communication cost**, which can 
sometimes get so high that the all-reduce takes more time than the computation 
itself.

So this function is built to answer questions related to that cost:

- The size of the activation tensor in bytes
- The volume each GPU sends/receives to perform one all-reduce
- The total volume of data moved across the entire model
- The time taken, based on how fast the GPU network connection is

## The Approach

The answer comes down to a simple mathematical breakdown:

### 1. Size of the activation tensor in bytes

For the size of the activation tensor (in elements):

```
batch_size * sequence_length * hidden_size
```

To convert it to bytes, we multiply by `bytes_per_element`.

### 2. Volume per GPU for one all-reduce

We use the **ring all-reduce** approach:

```
2 * (P - 1) / P * (size of activation tensor in bytes)
```

Here, `P` represents the number of GPUs.

### 3. Total volume across the entire model

For the total, we simply multiply the volume needed for one all-reduce by the 
number of layers and the number of all-reduces per layer.

### 4. Time taken, based on network bandwidth

First, we convert bandwidth from GB/s to bytes/s:

```
bandwidth_gb_per_sec * 1e9
```

Then we divide the total volume calculated for the entire model by 
`bandwidth_bytes_per_sec` to get the time in seconds, and **multiply by 1000** 
to convert it to milliseconds.

## Result

After doing all the calculations, we get a full cost breakdown for the entire 
model's communication overhead.

![alt text](/results/problem-438.png)



*That's Tensor Parallelism All-Reduce Communication Cost.*

— Manjil Budhathoki
