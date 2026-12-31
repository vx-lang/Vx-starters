# will-it-fit-mini

Place a small `i4` tensor in device memory. The A100 machine file accepts it. The H100 machine file refuses it with `E6026`, because that device does not list `i4`.

```sh
./build.sh
```
