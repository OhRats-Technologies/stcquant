# STCQuant narration script

One line per beat. `[play]` marks the interactive pauses. Everything else plays through.

## 00 signal
1. When a language model reads a sequence of tokens, every token leaves behind a key vector and a value vector in every layer, and the model keeps all of them around until the end.
2. Here each dot is one of those vectors. Once we rotate them and fix their scale, they end up lying close to the surface of a sphere.
3. In this video, we build STCQuant, a quantizer for exactly these vectors. On Qwen3-4B at about 3.1 bits per number, it gets a KL divergence three times lower than TurboQuant.
4. We will start from a single number and work our way up to that sphere. But first, why does this memory matter at all?

## 01 the cache remembers everything
1. Let's compute the size of the KV cache for Qwen3-4B. For every token, we store two vectors, the key and the value.
2. The model has 36 layers with 8 key value heads each. Each vector has 128 numbers, and in 16-bit floating point each number takes 2 bytes.
3. Multiplying it all together, one token costs 147,456 bytes. So with 128 thousand tokens in context, the cache takes about 19 gigabytes.
4. In contrast, the weights of the model take only 8 gigabytes. And on every decoding step, we read the whole cache from memory again.
5. If we store each number in 3 bits instead of 16, the same cache shrinks to about 3.6 gigabytes.
6. But fewer bits means each number gets rounded more coarsely. So let's start with a single number and see what rounding costs us.

## 02 one number, R bits
1. Here is a bell curve with variance one, and we draw our numbers from it. With R bits, each number has to land on one of 2 to the R levels. So with two bits, we get four levels.
2. Each sample falls and snaps to its nearest level. For example, a sample at 0.8 snaps to the level at 0.5, so it moves by 0.3. That distance, shown in red, is the rounding error.
3. To measure how good the quantizer is, we square each error and average over many samples. This is the mean squared error, and we call it the distortion D. With four levels, it comes out to 0.1188.
4. Now let's add a bit. With three bits we have eight levels, and the error drops to 0.0374, roughly a third of what we had.
5. With four bits, it drops by about three again, to 0.0115.
6. So every extra bit helps. But can we keep going like this forever, or is there a limit to how low the error can go? To answer that, we need one idea from Shannon.

## 03 thin shells
1. Shannon's idea was to stop rounding one number at a time. Instead, we take n numbers together and treat them as one vector. Here is one vector with 16 numbers, drawn as bars.
2. Its squared length is the sum of the squares of its numbers. So let's turn each number into a block whose height is its square, and stack the blocks.
3. Each square is sigma squared on average, which is one here. So the stack should reach about n times sigma squared, or 16. This vector gets 14.04, which is close.
4. Now let's do this for many vectors and divide each squared length by n. With a few numbers the spread is wide. But as n grows, almost every vector lands right at sigma squared.
5. So in high dimensions, almost all vectors have nearly the same length, the square root of n sigma squared. If we draw each vector as a dot, the cloud becomes a thin shell around one big ball.

## 04 counting small balls
1. Now pick one codeword c. It stands in for the vectors around it. The error x minus c also has n numbers, and if each has squared error D on average, the same argument gives a length of root n D. So each codeword covers a small ball.
2. How many small balls do we need to cover the big one? That depends on how volume grows with the radius. If we cut a segment in half, two copies fill it.
3. If we halve a square, we need four copies, and for a cube we need eight.
4. In n dimensions, halving the radius takes 2 to the n copies. More generally, a radius k times smaller takes k to the n copies.
5. Here the big radius is root n sigma squared and the small one is root n D. Their ratio is the square root of sigma squared over D, so we need at least that ratio to the power n codewords.

## 05 solving for the floor
1. How many codewords can we afford? Each of the n numbers gets R bits, so the vector gets n times R bits, and every pattern of those bits names one codeword. With 2 numbers and 2 bits each, we get 16 labels, from 0000 to 1111.
2. So 2 to the n R has to be at least the ratio to the power n. Both sides are something to the power n, so we take the n-th root and the n disappears. 2 to the R must be at least the ratio of the radii.
3. This means we can think about one coordinate at a time. R bits cut each axis into 2 to the R pieces. With one bit we get 2 pieces, with two bits 4, and with three bits 8.
4. Each piece is 2 to the R times narrower, so the squared error is 4 to the R times smaller. That gives us the bound: D is at least sigma squared times 4 to the minus R.
5. [play] Try changing R here. Each extra bit gives four times as many codewords, so the small radius halves and the error drops by four.
6. Shannon also proved that, as n grows, randomly chosen codebooks reach this floor. But searching a random codebook is hopeless in practice. Real quantizers leave gaps, like the holes between these disks, and the rest of this video is about closing them.

## 06 the gap
1. Let's go back to our single number and put that floor right next to it. The plot shows the error in decibels, which is ten times the log of the error.
2. On this scale, a factor of four is about 6 decibels. So every extra bit moves the floor down by 6 decibels, and it becomes a straight line.
3. The red mark is our four-level quantizer. It got 0.1188, while the floor is 0.0625. So we are 2.79 decibels above the floor, almost twice the error the bound allows.
4. [play] Try different numbers of bits and different spacings. Notice that as we add bits, the evenly spaced grid falls further behind the floor.
5. Spacing the levels unevenly helps, but only up to a point. Even the Lloyd-Max quantizer, the best possible scalar quantizer, stays 4.35 decibels above the floor at high rates. That is 2.7 times more error than the bound allows.
6. So where does this gap come from? It turns out there are two separate causes, and we will look at them one at a time.

## 07 packing
1. The first cause is called packing. To see it, we need two numbers at once. The first number goes along the horizontal axis, and the second one along the vertical axis. So this is not a picture of an embedding, just a pair of coordinates.
2. If we round each number on its own, 1.35 goes to 1, and minus 0.8 goes to minus 1. So the point moves to the amber dot at 1, minus 1, which sits on a square grid.
3. Every amber dot owns a cell, which is the set of all the points that round to it. When we round each number separately, every cell is a square. Here are many pairs with their rounding errors in red.
4. But a square has corners, and the points near a corner are far away from the center, because the corner sticks out. These are the longest red lines.
5. If we round the two numbers together instead, we can use hexagons, with the same number of cells per area. The hexagons are rounder than squares, so the average error drops.
6. To compare cell shapes fairly, we use the normalized second moment, G. This is the mean squared error per number when the cell is scaled to have an area of one. For a square it is one twelfth, or 0.0833, and for the hexagon it is 0.0802.
7. The best shape would be a sphere, with G equal to 1 over 2 pi e. Compared with the square, that is a gain of 1.53 decibels. Spheres cannot tile space, but lattices in more dimensions get closer and closer.

## 08 shaping
1. The second cause is called shaping, and it is about the overall region that all the codewords cover. Here we draw three numbers as a single point in 3D.
2. As we saw in Shannon's argument, a Gaussian vector in many dimensions lands near a sphere of radius root D. The plot on the right shows how the lengths pile up at one radius as D grows.
3. But a grid of scalar levels covers a cube, not a ball. At 128 dimensions, the ball fills only a tiny part of the cube. As a result, most of the codewords sit in corners that no real vector ever visits.
4. Shaping one number at a time costs 2.82 decibels. The E8 lattice shapes 8 numbers together, and the Leech lattice shapes 24. But a key vector has 128 numbers.
5. So our goal is to pack as well as a lattice does, and at the same time shape across all 128 numbers at once.

## 09 rotate before you round
1. Before we quantize, we want our vectors to look Gaussian. But real key vectors have a few channels with very large values, which we call outliers.
2. Here is a vector of 16 numbers, and a single channel holds almost all the energy. A grid wide enough to fit this spike wastes most of its levels on the small numbers.
3. To spread the spike out, we rotate the vector with the Walsh-Hadamard transform. At each stage, we pair up two numbers and replace them with their sum and their difference, divided by root two.
4. After four stages, every output mixes every input. So the spike of 0.95 gets spread out to about 0.24 in each of the 16 channels.
5. Because this is a rotation, the length stays exactly the same, so we lose no information. And we never store a matrix. It only takes D log D additions.
6. However, a flat input can turn into a spike again. So in practice, we flip random signs, rotate, flip again and rotate once more. After that, the coordinates behave like Gaussian samples.

## 10 one vector, rotated
1. Before we go deeper, let's pick one vector and follow it all the way through. Here are 8 numbers from a key, the kind of vector the cache stores. Most of them are small, but the third one is 4.1. That is an outlier.
2. Suppose we just round each number to one of 4 levels, which is 2 bits each. To reach the outlier, the levels have to go out to 4.1, so they end up 2.73 apart. The small numbers all land far from a level, and the mean squared error is 1.124.
3. So one outlier forces a coarse grid on everything else. Let's fix that first.
4. We flip the sign of some coordinates, picked at random once and shared by every vector. The flipped ones are in rose. Flipping signs doesn't change the length.
5. Then we run the Hadamard butterfly. At each of the three stages, pairs of numbers become their sum and their difference, divided by root 2. Watch the outlier get spread over all the others.
6. The length is still 4.16, but the largest value is now about 2 instead of 4.1. No single number dominates anymore.
7. Last, we multiply by one number so the values sit on the scale of our half-integer grid. Each grid line has the color of its coset.

## 11 why cosets and states
1. So far, rounding each number on its own wastes 1.53 decibels on packing, and searching a lattice in 128 dimensions is far too slow. Let's look for a cheaper idea. With R bits, our grid has a fixed spacing, here 2, and each target rounds to its nearest level.
2. If we had one more bit, we could use a grid twice as fine. The errors get much smaller, but we pay that extra bit for every number.
3. This idea comes from Ungerboeck's work on coded modulation in the 1980s. We split the fine grid into four interleaved groups, c0 to c3, which we call cosets.
4. Two cosets together, c0 and c2, form a grid with the original spacing of 2. And c1 with c3 forms a second grid of the same spacing, shifted by 1. Call them grid A and grid B.
5. So every number could use grid A or grid B, whichever is closer. But if each number picks freely, we have to store that choice, which costs the extra bit again.
6. The trick is to let the earlier choices decide which grid the next number may use. We keep a small number, called the state, that is updated by each choice. An even state allows grid A, and an odd state allows grid B.
7. The decoder follows the same rule, so it always knows which grid comes next, and this costs no extra bits. That is what we mean by each choice depending on the ones before it.
8. The encoder can still steer the whole sequence, because each choice also sets up the grids that follow. Drawing every possible sequence of states gives a graph called a trellis, which is what we build next.

## 12 trellis coded quantization
1. Here are the four cosets again, laid out on the half integers. The colors repeat every four units, so 0.5 and 4.5 share the same color.
2. Now we build the real thing, one piece at a time.
3. Next, we add a small state machine with four states. In each state, only two of the four colors are allowed.
4. At each step, we spend one bit to choose a branch. This branch also moves the machine to its next state.
5. So a path through this graph gives us one codeword. This way, each number can reach a fine grid of levels, while we only pay the bits for a coarse one.
6. To find the best path, we use the Viterbi algorithm. It only remembers the best way into each state, so the work grows linearly with the length of the vector.
7. [play] Try dragging the targets around and see how the best path follows them.
8. This is called trellis coded quantization, and it packs well across the whole vector. But there are two problems.
9. First, its codebook is still a cube made of one dimensional levels. Second, every path has to start in state zero.

## 13 encoding our vector
1. Now let's encode our vector. The white dots are the 8 targets, each on its own ladder of half integers. Below is the trellis, with 16 states.
2. The Viterbi algorithm sweeps from left to right. For every state, it keeps only the cheapest way to get there. Brighter states are cheaper so far.
3. At the end, it takes the cheapest final state and walks back. That gives one path. At each step, the state allows only two cosets, and each target snaps to the nearest allowed level. The red lines are the errors.
4. Look at the start, though. The path had to begin in state 0. That was fixed in advance, not chosen for this vector.
5. The total squared error on this open path is 1.914. Keep that number in mind.

## 14 close the loop
1. Let's fix the second problem first, since it is easier. We roll the trellis into a circle, and the path has to end in the same state where it started.
2. This is called a tail-biting trellis. Now there is no first coordinate anymore.
3. Here we measure the error at each position, averaged over many random vectors. With a fixed start, the first few coordinates pay more, because the path has fewer choices there. In contrast, with the closed loop, every position gets the same error.
4. But there is a catch. Now we have to try one loop for every possible start state, and both signs. At 64 states, that is 128 Viterbi passes for every vector.
5. Fortunately, we can cut the circle in the middle and run two half passes instead. This gives us a lower bound on the cost of every loop at once.
6. If a loop's bound is already worse than the best answer we found so far, we can skip it. At 64 states, this removes more than 98% of the loops, and the result is still exactly optimal.

## 15 closing our vector
1. Now we close the loop on our vector. We try each of the 16 states as both start and end, and run Viterbi each time. Each bar on the right is the error of one loop.
2. State 4 wins, with a total error of 1.609.
3. Here is the closed path, starting and ending in state 4. Its error is about 16 percent lower than the open path. That is the start penalty from before, gone for this vector.
4. And the decoder is never told the start state. We'll see how it finds it when we decode.

## 16 squares of half integers
1. Our codewords use half integers, the numbers halfway between whole numbers, like 0.5, 1.5 or 5.5. Each one is a whole number m plus one half. For 5.5, m is 5.
2. To get the energy of a codeword, we need the square of each coordinate. Let's double first: 2 times 5.5 is 11, an odd whole number. So the square of 5.5 is 11 squared divided by 4, and we can count 11 squared with dots.
3. Every odd square has exactly one dot in the center.
4. The other 120 dots split into four rectangles of 5 by 6, arranged like a pinwheel. Each rectangle is the previous one turned by a quarter.
5. Now each 5 by 6 rectangle splits along a staircase into two triangles. Each triangle has 1 plus 2 plus 3 plus 4 plus 5 dots, which is 15, the fifth triangle number.
6. Let's pull the eight triangles apart so we can see them.
7. So 121 is 1 plus 8 times 15. If we divide by 4, 5.5 squared, which is 30.25, equals one quarter plus twice 15.
8. And this works for every m, not just 5. Here it is with smaller squares.
9. And with larger ones. The center dot and the eight triangles are always there.
10. Now take a vector with 4 coordinates. Each coordinate gives one quarter plus twice its triangle number. Adding them up, the squared length is 1 plus twice 10, which is 21, and we can check this directly with the decimals.
11. So if we cap the sum of triangle numbers at a budget K, the squared length can never pass D over 4 plus 2 K. This means every codeword lies inside one ball, and we only had to count integers to get there.

## 17 a sphere built from integers
1. But how do we turn the integers into a path through the trellis? Here we have 8 integers. For each one, its value mod 8 tells us its type, A or B.
2. The type fixes the branch bit, the state fixes the coset, and the coset fixes the sign. So the integers alone decide the whole path, and then the trellis just follows.
3. To close the loop, we solve for the start state directly, and this only takes a few XOR operations on 4 bits.
4. [play] Try changing the integers. The path, the signs and the closing state all update, but the energy only depends on the triangle numbers.
5. As a result, every list of integers within the budget gives exactly one closed path. So the codebook is a ball, and its size depends only on K.
6. Here is the codebook in three dimensions. When we change the number of states, the points move around, but the count stays exactly the same.
7. And we get one more thing for free. The negative of a codeword is never a codeword itself. So we can add all the negatives and double the codebook. We call the result C star.
8. [play] Try different numbers of states and different energy budgets.

## 18 our vector as integers
1. From the closed path, we keep only the half integers. Each one becomes a whole number m, its size minus one half.
2. Each m is a triangle of dots. The triangles add up to K equals 11, so the squared length is 2 plus 2 times 11, which is 24. Our vector sits inside the ball.
3. We store these 8 integers and a single sign bit. Everything else, the sign of each number, the states, the start state, comes back from the integers.

## 19 thirty-two bits at a time
1. Next, we need to store each codeword as bits. Remember that a codeword is just a list of integers inside the budget.
2. We could number every codeword exactly. But at 128 dimensions and 3 bits, that index is 384 bits long, while a GPU works with 32-bit integers.
3. So instead, we use rANS. This is an entropy coder whose whole state fits in a single 32-bit register.
4. Its table of probabilities falls off with the triangle numbers, which matches how much energy each integer costs.
5. We push each integer into the register, and then whenever the register gets too large, a byte comes out at the bottom.
6. We proved a bound on the total size for every codeword in the ball. So each vector fits in a fixed slot, and nothing ever overflows.
7. To decode, we run the same steps backwards and feed the integers straight into the trellis walk. On one RTX 3090, this decodes 56.5 million vectors of 128 dimensions per second. And inside attention, the same steps run in the kernel itself, so we never expand the cache back to 16 bits in memory.

## 20 our vector in bytes
1. To turn our integers into bytes, we use a probability table. Small values of m are common, so they get big shares. Each step up in triangle size makes a value rarer.
2. The rANS coder takes the integers from last to first. Each one grows the 32-bit register a little. Common values grow it less, rare ones more. When it gets too big, a byte drops out the bottom.
3. At the end, the register itself is flushed out. Our vector fits in 5 bytes.
4. The integers themselves cost about 15 bits, under 2 bits per number. The rest is the register flush, paid once per head.

## 21 one number for length
1. Each vector also stores a single scale. The codeword gives us a direction, and the scale tells us how far to go along it.
2. To get the smallest squared error, we project y onto the codeword. So the scale is the dot product of y and c, divided by the squared length of c.
3. But attention works with inner products. And this projection always comes out a bit too short, so the inner products are too small on average.
4. To remove this bias, we stretch the scale a little. Now it becomes the squared length of y, divided by the dot product of y and c.
5. A single formula, s-star of mu, gives every tradeoff between these two choices. It even includes a third choice, where the stored vector has exactly the right length, so the magnitude error is zero. And it costs no extra bits.
6. On OpenAI embeddings at 4 bits, the unbiased version lands within 5% of the theoretical floor.

## 22 our vector, scaled
1. Now the length. Here is the rotated vector in cyan, and our codeword in amber. The codeword lives on the integer scale, so it's a bit too big.
2. We shrink it by one number, the scale, here 0.821. That is the best fit along the codeword's direction, and the error drops to 0.141 per number.
3. So the stored record is 5 bytes, one sign bit and a 16-bit scale. That is everything the decoder gets.

## 23 decoding it back
1. Decoding runs everything backwards. The rANS decoder reads the bytes and hands back the integers in order. 2, 1, 0, 1, 1, 2, 1, 1.
2. From those integers alone, the decoder solves for the start state, which is 4, and walks the trellis. Each step tells it the coset, so it knows every sign. On the GPU, we simply keep the start state in a small header, which skips the solve, and then fold eight steps of the walk into a single XOR.
3. Then it multiplies by the scale.
4. And it runs the butterfly backwards. The Hadamard transform is its own inverse, so it's the same three stages, then the same sign flips. Inside attention, we skip this step entirely, by folding the rotation into the value and output weights ahead of time.
5. Here is the result over the original. The mean squared error is 0.141, about 6.5 percent of the vector's energy. The naive 4-level grid spent 2 bits per number and got 1.124. Ours spends fewer bits and gets 8 times less error.
6. And that's one vector. The real system does this for every key and value in the cache, millions of times, in parallel.

## 24 what it buys
1. So how well does all of this work? This chart shows how far each method sits above Shannon's floor for Gaussian vectors, in decibels.
2. A scalar quantizer sits at 4.35. The E8 lattice gets down to 1.38, and the Leech lattice to 0.68.
3. STCQuant at 128 dimensions, with 5 bits and 256 states, reaches minus 0.038. This is below the asymptotic floor, which is possible at a finite dimension, and only 0.086 decibels from the exact bound.
4. On Qwen3-4B, we quantize every key and value over 8,192 tokens of WikiText. At about 3.1 bits, the KL divergence is 0.031.
5. With the same key centering, that is 2.3 times lower than PolarQuant, 3.1 times lower than TurboQuant, and 1.6 times lower than the E8 lattice. And at 2 bits, it cuts KL by up to 2.5 times below KVarN, a recent two-bit cache quantizer, on both Qwen3-4B and Llama-3.1-8B.
6. On embeddings with 1536 dimensions at 4 bits, the inner product error is 1.05 times the floor. The other methods sit between 1.9 and 2.9 times.
7. At 1536 dimensions, STCQuant decodes 4.04 million vectors per second, beating both TurboQuant and PolarQuant.
8. Now we put it inside a real attention kernel, at 32 thousand tokens of context. We have two GPU modes. The exact mode packs two integers at a time into 16-bit words, and it is called two-symbol. The Turbo mode of STCQuant, which has no relation to TurboQuant, skips entropy coding and uses four fixed magnitudes on the same trellis.
9. On an RTX 3090, the exact mode is 1.16 times faster than uncompressed FP16 attention, and 2.4 times faster than KVarN. The Turbo mode is 1.6 times faster than FP16, 3.4 times faster than KVarN, and it encodes up to 4.7 times faster.

## 25 closed
1. So, let's recap. First, we rotate each vector so that it looks Gaussian.
2. Then we count its energy with triangle numbers, close the trellis into a loop, and add the negatives.
3. Finally, we pack the integers into 32-bit words and store one scale per vector. There is no lookup table and no calibration step.
4. In our fork of Halo, this runs as an opt-in KV cache that keeps the packed bytes in GPU memory, and we turn it on with one environment variable.
5. The bijection, fused kernels, and autoregressive bounds are checked in Lean 4, across 275 theorems with no gaps.
6. You can find the links to the paper and the code below.
