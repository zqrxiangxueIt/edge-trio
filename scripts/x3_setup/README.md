# X3 开机自恢复

让 RDK X3 断电之后自己回到网络里，并且留在路由器信号好的那个小区上。在 PC 上运行一次：

```
bash scripts/x3_setup/install.sh
```

板子的地址、用户和密钥从 `config.local.json` 读（`x3_user`、`x3_host`、`x3_key`、`x3_dir`）。这里没有板子专属的值：路由器的连接名、优先小区和网关由安装脚本在板子上探测出来，写进板上的 `/etc/default/wifi-guard`。

## 为什么需要它（都是实测，见 `docs/board-notes.md` 第 1、4 节）

- **X3 没有断电续航的时钟。** 每次上电系统时间都回到镜像日期（2025-06），tailscaled 的握手全部失败（证书尚未生效），要等 NTP 慢慢把时间校正才能连上；而镜像默认的 Ubuntu 时间服务器在国内基本不应答。
- **路由器会在两个小区之间摆动这块板子。** 在它所在的位置，2.4 GHz 小区是 −41 dBm、零丢包；5 GHz 小区是 −50 到 −52 dBm、链路质量 74，对 PC 丢包 20% 到 66%，对树莓派约 50%。路由器的频段引导会不定期把板子从 2.4 GHz 踢到 5 GHz 上，所以一次性重新关联没有用。

## 装了什么

| 板上的文件 | 作用 |
|---|---|
| `/usr/local/sbin/boot_time_sync.py`、`wait_sane_clock.py`，`boot-time-sync.service` | 网络通了之后做一次 SNTP，把时钟一次拨准；拨不准每 3 秒重试，约两分钟。实测上电后第 17 秒时钟拨准 |
| `tailscaled.service.d/10-wait-for-clock.conf` | tailscaled 排在对时之后启动，启动前先等时钟合理 |
| `/etc/ntp.conf` 里追加的两个 server | 阿里云、腾讯。原文件备份为 `ntp.conf.bak-x3setup` |
| `/usr/local/sbin/wifi-guard.sh`，`wifi-guard.service`、`wifi-guard.timer` | 每分钟检查一次：不在优先小区上，或者丢包超过 10%，就重新关联；两分钟以上没关联上重新激活，四分钟撤掉固定，七分钟重启兜底（六小时内最多两次） |
| `/etc/default/wifi-guard` | `CON`（连接名）、`GOOD`（优先小区的 BSSID）、`GW`（网关） |

日志在板上的 `/var/log/wifi-guard.log`，只有出事时才有行。看它工作：`journalctl -u wifi-guard.service -f`。

默认把优先小区选成当前 SSID 下信号最强的 2.4 GHz 小区。要用别的小区：`bash scripts/x3_setup/install.sh --good-bssid xx:xx:xx:xx:xx:xx`。只装对时这一半：`--no-wifi-guard`。

## 实测

2026-12-22 到 23 日在这块板子上：

- 真实断电重启一次：上电后第 17 秒时钟拨准，第 25 秒 Tailscale 进入运行状态，全程无人操作。
- 看门狗第一次运行：板子在 5 GHz 小区上、到网关丢包 50%，8 秒后回到 2.4 GHz 小区。
- 固定到 2.4 GHz 并关掉省电之后：PC 到 X3 的 ping 60 发 60 收，X3 到网关 50 发 50 收，树莓派到 X3 的 TCP 吞吐 5.84 MB/s。

## 还没解决的

两块板子之间互相 ping 仍有 5% 到 10% 的小包丢包（两台都是无线，经由路由器转发），原因没有查清。TCP 能扛住，帧流能跑，但对延迟的分位数有影响。
