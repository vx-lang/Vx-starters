# place-and-transfer

Put a small tensor in GPU memory, then bring it back to the host. It prints `2`.

`src/missing.vx` is the same idea without the transfer back. The compiler rejects it with `E6003`, because the host cannot read GPU memory directly.

```sh
./build.sh
```
