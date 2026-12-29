# SO-101 Bench in a VM (Isaac Sim 5.1 on driver 580, GPU 0) + policies on host GPUs 1-3

## Why

Isaac Sim 5.1 RTX renderer segfaults on this host (driver 595.112.07) whenever cameras are enabled:
`librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` during `UsdManager::createHydraEngine`.
Headless without cameras starts fine. Same crash, same offset: isaac-sim/IsaacSim#912 (RTX 3090, Ubuntu 22.04:
595/615 crash, 580.126.09 works), #677 (595.71, fixed by Isaac Sim 6.0), #651 (NVIDIA: 5.1 validated on R580 only).
Isaac Sim 5.1 tested driver: 580.65.06.

Docker/Podman cannot help: containers share the host kernel module (595); user-space driver libs must match it
exactly. A VM has its own kernel, so it can run driver 580 on a passed-through GPU while the host keeps 595.

## Verified host facts (workstation06)

- CPU virtualization (vmx) present, `/dev/kvm` exists, IOMMU enabled.
- 36 cores, 93 GB RAM, 409 GB free disk. Ubuntu 22.04.5, kernel 6.8.0-149.
- GPU 0 = `19:00.0` `[10de:2204]` RTX 3090, no display attached. IOMMU group 12 = `19:00.0` + `19:00.1` (its HDMI audio) only.
- Other GPUs: `1a:00.0` (group 13), `67:00.0` (group 6), `68:00.0` (group 7), each alone with its audio function.
- All 4 GPUs share device id `10de:2204`: do NOT use `vfio-pci.ids=` (would take all 4); bind by PCI address (`driver_override`).
- Live unbind of GPU 0 from nvidia 595 crashes the kernel driver (`NVRM: Attempting to remove device 0000:19:00.0 with
  non-zero usage count`, nvidia-drm holds it) and wedges the device until reboot. So GPU 0 must go to vfio-pci at boot.
- qemu / libvirt not installed. Host NIC `eno1` 10.91.103.111/23.
- Passthrough takes the whole GPU (GeForce: no vGPU / MIG).

## Phase A: host (sudo, once)

1. Install:
   ```bash
   sudo apt install qemu-kvm libvirt-daemon-system virtinst ovmf
   sudo usermod -aG libvirt,kvm dlyakhov   # re-login (new ssh session)
   echo 'export LIBVIRT_DEFAULT_URI=qemu:///system' >> ~/.bashrc   # non-root default is qemu:///session: no KVM, no passthrough
   ```
   Check: `id` lists `libvirt,kvm`; `virsh net-list --all` shows `default` (if inactive: `virsh net-start default && virsh net-autostart default`).
2. Bind GPU 0 + audio to vfio-pci at boot, before nvidia / snd_hda_intel load, then reboot:
   ```bash
   sudo tee /etc/modprobe.d/vfio-gpu0.conf <<'EOF'
   softdep nvidia pre: vfio-pci
   softdep snd_hda_intel pre: vfio-pci
   install vfio-pci for d in 0000:19:00.0 0000:19:00.1; do echo vfio-pci > /sys/bus/pci/devices/$d/driver_override; done; /sbin/modprobe --ignore-install vfio-pci
   EOF
   sudo update-initramfs -u && sudo reboot
   ```
   Check: `nvidia-smi -L` = 3 GPUs; `readlink /sys/bus/pci/devices/0000:19:00.{0,1}/driver` both end in `vfio-pci`.
3. Create the VM (12 vCPU, 32 GB, 150 GB disk, UEFI, GPU 0 + audio, repo shared via virtiofs). DONE 2026-12-28.
   Ubuntu cloud image + NoCloud seed ISO (`~/vm/{user-data,meta-data,network-config}` -> `~/vm/seed.iso`).
   User `dlyakhov` uid 1006 = host uid (virtiofs ownership matches), NOPASSWD sudo.
   Host has no private key for `id_ed25519.pub` (it lives on the laptop, no agent), so a dedicated passwordless
   `~/.ssh/id_isaac580` is authorized; `~/.ssh/config` `Host isaac580` -> `192.168.122.157`. Use `ssh isaac580`.
   ```bash
   cd ~/vm && xorriso -as mkisofs -o seed.iso -V cidata -J -r user-data meta-data network-config
   virt-install --name isaac580 --vcpus 12 --memory 32768 \
     --memorybacking source.type=memfd,access.mode=shared \
     --disk /var/lib/libvirt/images/isaac580.qcow2 --import --os-variant ubuntu22.04 --boot uefi \
     --disk ~/vm/seed.iso,device=cdrom --graphics none --noautoconsole \
     --network network=default \
     --hostdev 0000:19:00.0 --hostdev 0000:19:00.1 \
     --xml './devices/hostdev[1]/@managed=no' --xml './devices/hostdev[2]/@managed=no' \
     --filesystem source=/home/dlyakhov/Projects/physical-ai-studio,target=repo,driver.type=virtiofs
   ```
   - `managed=no`: libvirt must never rebind GPU 0 to nvidia (next start would unbind it again and crash).
     virt-install 4.0 has no `--hostdev ...,managed=` option, hence `--xml`.
   - Don't use `--cloud-init user-data=`: virt-install 4.0 writes an empty meta-data (no `instance-id`), NoCloud
     ignores the seed -> no user, no network, no ssh host keys.
   - Changing the seed: bump `instance-id`, rebuild ISO, then `virsh change-media isaac580 sda --eject` + `--insert`
     (rebuilding the file in place is not picked up by the running QEMU), `virsh reboot`.
   VM is on libvirt NAT `default`; the host is `192.168.122.1` there.

## Phase A2: 3 GPUs in the VM (2026-12-28)

VM gets `19:00`, `1a:00`, `67:00` (+ audio); host keeps `68:00` (Xorg's main GPU) for all policy servers.
No ReBAR (BAR1 = 256M), single NUMA node: no OVMF MMIO / pinning tweaks needed.
VM resized to 24 vCPU / 56 GiB (host keeps 12 threads / ~37 GB). Domain XML already updated (`~/vm/isaac580.xml`).

1. Host (sudo): add the new addresses to the vfio list, reboot:
   ```bash
   sudo sed -i 's/for d in 0000:19:00.0 0000:19:00.1;/for d in 0000:19:00.0 0000:19:00.1 0000:1a:00.0 0000:1a:00.1 0000:67:00.0 0000:67:00.1;/' /etc/modprobe.d/vfio-gpu0.conf
   sudo update-initramfs -u && sudo reboot
   ```
2. After reboot: host `nvidia-smi -L` = 1 GPU (`68:00`); `virsh start isaac580`; VM `nvidia-smi -L` = 3 GPUs.
   DONE 2026-12-28: VM 24 vCPU / 54 GiB usable, 3x RTX 3090 on 580.196.07 (guest bus 06, 0A, 0C), repo mounted.

## Phase B: inside the VM

0. Proxy: host egress goes through `proxy-chain.intel.com` (911/912). VM `/etc/environment` has `http(s)_proxy`,
   `HTTP(S)_PROXY`, `no_proxy=localhost,127.0.0.1,192.168.0.0/16,intel.com`. Snap store is unreachable: uv via astral installer.
1. `sudo apt install nvidia-driver-580 libvulkan1 build-essential git`, reboot. DONE: 580.196.07, 1x RTX 3090.
   OVMF Secure Boot blocks the unsigned DKMS module: domain XML `<os><firmware>` has `secure-boot` and
   `enrolled-keys` disabled (`virsh undefine --nvram` + `define ~/vm/isaac580.xml`, disk kept).
2. Mount the repo at the same path as on the host (`/etc/fstab`). DONE:
   `repo /home/dlyakhov/Projects/physical-ai-studio virtiofs defaults,nofail 0 0`
3. Install IsaacLab 2.3.2 + isaacsim 5.1.0 into `~/IsaacLab/env_isaaclab` (VM script `~/install_isaac.sh`, log
   `~/install_isaac.log`): uv venv py3.11, `pip install isaacsim[all,extscache]==5.1.0`, `isaaclab.sh --install`,
   `pip install -e so101_bench/source/so101_bench`. Assets are already in the shared repo (no download). DONE.
   - HTTP proxy port 911 is unreachable from the VM; 912 works for http and https, so both point at 912.
   - `isaaclab.sh` uses `uv` for uv-made venvs: `~/.local/bin` must be on PATH.
   - `flatdict==4.0.1` build needs `pkg_resources`: `uv pip install "setuptools<81" wheel`,
     `uv pip install --no-build-isolation flatdict==4.0.1`, then `isaaclab.sh --install`.
   - Minimal cloud image lacks RTX/MDL deps: `apt install libglu1-mesa libxt6 libsm6 libice6 libxrandr2 libxi6
     libxinerama1 libxcursor1 libegl1`.
4. Smoke test (must print `SIM OK`). DONE 2026-12-28 (needs `PATH=$HOME/.local/bin:$PATH` over ssh):
   ```bash
   cd ~/Projects/physical-ai-studio/so101_bench
   VIRTUAL_ENV=~/IsaacLab/env_isaaclab OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/isaaclab.sh -p -c \
     "from isaaclab.app import AppLauncher; AppLauncher({'headless': True, 'enable_cameras': True}); print('SIM OK')"
   ```
5. From the host: `ssh -o BatchMode=yes isaac580 true` works (DONE).

## Phase C: code (DONE 2026-12-28; `test_rank_so101.py` passes, VM -> `192.168.122.1` HTTP checked)

As built (revised 2026-12-29): `rank_so101.py` keys `sim_ssh`, `sim_root`, `sim_gpus`. The policy server stays on
`127.0.0.1`; each sim's ssh carries `-R 127.0.0.1:<port>:127.0.0.1:<port>`, so the sim talks to `127.0.0.1` in the VM
(no bind address, no firewall/proxy issues). `tasks.jsonl` goes over ssh stdin to `/tmp/so101_rank/...` in the VM, so
the sweep host needs no shared filesystem. `sim_gpus` slots may repeat (each worker flocks `out_dir/.sim_slot<i>.lock`
and passes `--device cuda:N`; AppLauncher sets `activeGpu`/physics GPU from it). Original plan:

1. `real2sim_server.serve(..., host="127.0.0.1")`: bind address as a parameter (now hardcoded, `real2sim_server.py` L112).
2. `rank_so101.py` cfg keys:
   - `sim_ssh` (default `""` = launch sims locally, as today),
   - `policy_bind` (default `"127.0.0.1"`).
3. With `sim_ssh` set:
   - `serve(..., host=policy_bind)`, sim flag `--policy_host policy_bind`;
   - sim command = `ssh -o BatchMode=yes <sim_ssh> "cd <so101_root> && VIRTUAL_ENV=... OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 <isaaclab.sh> -p scripts/molmoact2_eval.py ..."`;
   - ssh stdout -> local `eval.log`, so result parsing is unchanged;
   - host `CUDA_VISIBLE_DEVICES` is not forwarded through ssh. VM has 3 GPUs: pin each sim to one via Kit
     (`--device cuda:N` + `--/renderer/activeGpu=N`), not `CUDA_VISIBLE_DEVICES` (Kit reports bad CUDA state).
4. Bind the policy server to `192.168.122.1` only (reachable from the VM only). Never `0.0.0.0`: the server has no auth.
5. New `int8_research/so101/g7_val_vm.toml`: copy of `g7_val.toml`; all policy servers on host GPU `68:00`,
   sims on VM GPUs 0-2, `sim_ssh = "isaac580"`, `policy_bind = "192.168.122.1"`, same `out_dir`.
6. Known gap: if a worker dies, its remote sim keeps running (kill it in the VM by hand).

## Phase D: test, then run

1. One run, `num_episodes = 3`: `eval.log` has `Episode` lines, `fp.jsonl` has results (no `"error"`).
2. Watch `nvidia-smi` in the VM (1 sim per GPU) and on the host (3 policy servers on one 3090).
   If the host GPU doesn't fit 3 policies: 2 runs at a time.
3. Full run: `env/bin/python pi05_quant_rank.py int8_research/so101/g7_val_vm.toml`.

## Phase E: policies on ikvensx002 (8x A100), sims in this VM

A100 has no RT cores: no Isaac Sim there. ikvensx002 cannot reach workstation06:22 (checked: timeout); workstation06
can reach ikvensx002, so workstation06 opens a reverse tunnel and ikvensx002 sees the VM's sshd on its `127.0.0.1:2222`.

1. workstation06, in tmux, kept running (password once):
   `ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R 127.0.0.1:2222:192.168.122.157:22 devuser@10.102.76.247`
2. ikvensx002: key + ssh config, then put the `.pub` into the VM's `~/.ssh/authorized_keys`:
   ```
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_isaac580 -C devuser@ikvensx002
   printf 'Host isaac580\n  HostName 127.0.0.1\n  Port 2222\n  User dlyakhov\n  IdentityFile ~/.ssh/id_isaac580\n  IdentitiesOnly yes\n  ServerAliveInterval 30\n' >> ~/.ssh/config
   cat ~/.ssh/id_isaac580.pub
   ```
3. ikvensx002 repo (`~/dlyakhov/physical-ai-studio`): pull this branch; `git clone https://github.com/5hadytru/so101_bench`
   and `git -C so101_bench checkout 470e09e2` (same tasks/layouts as the VM; no assets, no Isaac).
4. Check from ikvensx002: `ssh -o BatchMode=yes isaac580 nvidia-smi -L` lists 3 GPUs.
5. Smoke test: `env/bin/python pi05_quant_rank.py int8_research/so101/test_fp_vm.toml` (fp, 3 trials, 1 sim, videos);
   then the full run. Measured 2026-12-30: one sim (2 cameras, recording) = ~8.3 GB RAM, 3-5.5 GB VRAM, so 8 sims
   need ~67 GB: VM raised to 72 GiB (`virsh setmaxmem/setmem isaac580 72G --config`, host keeps ~16 GB).
   `env/bin/python pi05_quant_rank.py int8_research/so101/g2_g4_g7_val_vm.toml`.

## Undo

`virsh shutdown isaac580`; `sudo rm /etc/modprobe.d/vfio-gpu0.conf && sudo update-initramfs -u && sudo reboot`.
Host is back to 4 GPUs on 595. To shrink the VM back to 1 GPU: remove the `1a`/`67` hostdevs (`virsh edit`) and
those addresses from the vfio list, reboot.

## Open

- Runs: `g7_val_vm.toml` keeps all 4; with `gpus = [0, 0, 0]` the 4th waits for a slot (a model reload per swap).
- 3-sim capacity: unverified.
