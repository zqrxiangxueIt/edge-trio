# X3 开机自恢复

让 RDK X3 断电之后自己回到网络里，并且留在路由器信号好的那个小区上。在 PC 上运行一次：

```
bash scripts/x3_setup/install.sh
```

板子插了 USB 无线网卡、要用它跑流量的话：

```
bash scripts/x3_setup/install.sh --usb-wifi
```

板子的地址、用户和密钥从 `config.local.json` 读（`x3_user`、`x3_host`、`x3_key`、`x3_dir`）。这里没有板子专属的值：路由器的连接名、优先小区和网关由安装脚本在板子上探测出来，写进板上的 `/etc/default/wifi-guard`。

这块板子从 2026-12-24 起只用 USB 网卡，看门狗和板载网卡都没有启用（见下面“只用 USB 网卡”一节）；“装了什么”和“两块网卡怎么配合”说的是 `install.sh --usb-wifi` 装出来的完整配置。

## 为什么需要它（都是实测，见 `docs/board-notes.md` 第 1、4 节）

- **X3 没有断电续航的时钟。** 每次上电系统时间都回到镜像日期（2025-06），tailscaled 的握手全部失败（证书尚未生效），要等 NTP 慢慢把时间校正才能连上；而镜像默认的 Ubuntu 时间服务器在国内基本不应答。
- **路由器会把板载网卡在两个小区之间摆动。** 路由器的频段引导要把双频设备赶到 5 GHz。板载网卡天线偏弱：在板子的位置，它收到 2.4 GHz 小区是 −44 dBm（插着 USB 网卡时 −54）、5 GHz 小区 −42 到 −52 dBm，在 5 GHz 上对 PC 丢包 20% 到 66%。引导把它从 2.4 GHz 踢到 5 GHz，一次性重新关联没有用。把它钉在 2.4 GHz 之后，路由器仍每隔 10 分钟左右断开它一次（每次离线约 10.7 秒）；见 `docs/board-notes.md` 1.9。
- **USB 无线网卡好得多。** 同一个位置，它收到两个小区都是 −35 dBm，搜到的 AP 是板载的 5 倍多（56 个对 10 个）。5 GHz 上 PC 到 X3 的吞吐 61 到 78 Mbit/s（板载 2.4 GHz 是 41 到 44），到网关的延迟平均 1.4 毫秒、最大 3.5 毫秒（板载平均 4 到 8 毫秒、最大 47 到 64 毫秒），丢包都是 0。所以两块网卡同时关联，USB 那块跑流量，板载的那块做后备。

## 装了什么

| 板上的文件 | 作用 |
|---|---|
| `/usr/local/sbin/boot_time_sync.py`、`wait_sane_clock.py`，`boot-time-sync.service` | 网络通了之后做一次 SNTP，把时钟一次拨准；拨不准每 3 秒重试，约两分钟。实测上电后第 17 秒时钟拨准 |
| `tailscaled.service.d/10-wait-for-clock.conf` | tailscaled 排在对时之后启动，启动前先等时钟合理 |
| `/etc/ntp.conf` 里追加的两个 server | 阿里云、腾讯。原文件备份为 `ntp.conf.bak-x3setup` |
| `/usr/local/sbin/wifi-guard.sh`，`wifi-guard.service`、`wifi-guard.timer` | 每分钟检查一次每块网卡（ping 绑定到各自的接口）：不在自己该在的小区上，或者丢包超过 10%，就重新关联；在小区上但丢包，第 5、10 分钟各原地重连一次，之后最多每 10 分钟一次；没关联上就重新激活，四分钟撤掉固定，之后每 15 分钟再试；**所有**网卡都没关联满七分钟才重启兜底（六小时内最多两次）；USB 网卡健康期间用防火墙规则让发进板子的流量不走板载网卡（见下）。每次调用 nmcli 限时 30 秒，NetworkManager 卡死也不会拖住一轮检查 |
| `/etc/default/wifi-guard` | 板载网卡：`CON`（连接名）、`GOOD`（优先小区的 BSSID）；`GW`（网关）。带 `--usb-wifi` 时还有 `IF2`、`CON2`、`GOOD2`、`BAND2`（USB 网卡的接口、连接名、小区、频段） |
| 带 `--usb-wifi`：NetworkManager 连接 `usb-wifi` | 和板载网卡同一个 SSID 和密码（在板上从现有配置里复制，不经过 PC），钉在 USB 网卡看到的最强的小区（一般是 5 GHz），开机自动连接，路由度量 50；板载那个改成 600 |

日志在板上的 `/var/log/wifi-guard.log`，只有出事时才有行；每块网卡每次检查在 `/var/log/wifi-link.log` 里留一行（小区、信号、速率、丢信标）。看它工作：`journalctl -u wifi-guard.service -f`。

默认把板载网卡的优先小区选成当前 SSID 下信号最强的 2.4 GHz 小区。要用别的小区：`bash scripts/x3_setup/install.sh --good-bssid xx:xx:xx:xx:xx:xx`。只装对时这一半：`--no-wifi-guard`。

## 两块网卡怎么配合

两块网卡一直同时关联着，各自持有一条默认路由。内核用度量小的那条（USB 50，板载 600），所以 **USB 网卡一掉线，它的路由随之消失，流量立刻改走板载网卡**，不依赖看门狗；它重新连上后流量自动回来。

看门狗在这之上多做三件事：

- 某块网卡掉线后 NetworkManager 自己没连回来，看门狗一分钟后重新激活它的配置。
- USB 网卡“关联着但不通”：第 5、10 分钟各原地重连一次；第 15 分钟仍然不通，就把它的路由度量改成 700，让板载网卡接管。之后它仍会每 10 分钟被重连一次（也许哪次就好了），但不会自动变回主网卡；要恢复，再运行一次 `install.sh --usb-wifi`。
- 两块网卡都没关联满七分钟才重启。只有一块不通时不会重启。
- **发进板子的流量**（树莓派的视频流、PC 发给 X3 的命令）：每台发送设备的 Tailscale 自己挑板子的地址，板子管不着。只要板载网卡的地址还能用，有的设备就会选它，于是每 10 分钟一次的被踢照样切断这些流量。所以 USB 网卡连续 3 分钟健康之后，看门狗用防火墙规则挡掉板载网卡上的 Tailscale 端口（UDP 41641，IPv4 和 IPv6 各一条），发送方探测那个地址不通，就改用 USB 网卡的地址；USB 网卡一不健康，规则立刻撤掉。规则不跨重启保存：开机后等 USB 网卡重新健康 3 分钟再建。这块板子的规则在旧式 iptables 表里，默认的 `iptables` 插不进去（报 `RULE_INSERT failed`），脚本发现这种提示就改用 `iptables-legacy`。
- 看门狗记住了网关地址。换了路由器或改了网段之后，重新运行 `install.sh`。

临时改用板载网卡跑流量：先停看门狗（`systemctl stop wifi-guard.timer`，否则它会重建那条规则），再删规则（`iptables-legacy -D INPUT -i wlan0 -p udp --dport 41641 -j DROP`，IPv6 用 `ip6tables-legacy`），最后 `nmcli con modify usb-wifi ipv4.route-metric 700 ipv6.route-metric 700`。恢复：再运行一次 `install.sh --usb-wifi`。

## 只用 USB 网卡（2026-12-24 起这块板子的现状）

这块板子从 2026-12-24 起没有在看门狗，板载网卡也不再自动连接，只用 USB 网卡。

起因是停看门狗之前核对的那一夜日志（11.6 小时）：板载网卡被路由器断开 72 次，其中 12 次要它去重新激活；“USB 网卡不健康”19 次，每一次都在板载网卡被断开之后 45 到 160 秒；USB 网卡自己一次也没有断开（`docs/board-notes.md` 1.10）。也就是说，两块网卡并用时剩下的毛病都来自板载网卡。只用 USB 网卡之后，没有被踢，没有误判，也不需要“发进板子的流量不走板载网卡”那条规则。

做法：

```
systemctl disable --now wifi-guard.timer
nmcli connection modify <板载连接名> connection.autoconnect no
nmcli connection down <板载连接名>
```

再删掉看门狗留下的两条规则（`iptables-legacy -S INPUT` 里 `-i wlan0 … --dport 41641 -j DROP` 那两条，IPv4 和 IPv6 各一条，用 `-D` 删）。板载网卡的配置没有删，只是不自动连接。

重启实测（2026-12-24 09:02）：开机第 15 秒 USB 网卡拿到地址，第 23 秒 Tailscale 上线并和 PC 建立直连；板载网卡保持断开。`usb-wifi` 是开机自动连接、重试不限次数，所以上电时路由器还没起来也不要紧，它会一直试到连上。

### USB 网卡出问题时：用网线兜底

没有备用网卡了，但板子有网口。这块板子网口上厂商原来的配置（`netplan-eth0`）是一个固定地址（192.168.127 网段的 .10，厂商镜像的默认值），是给电脑直连用的，插到路由器上拿不到局域网地址，电脑连不进去。所以另加了一个自动获取地址的配置 `eth0-dhcp`（自动连接，优先级高于厂商那个，重试不限次数；厂商那个保留着）。恢复步骤：

1. 用网线把板子接到路由器上。不用重启，NetworkManager 会自己激活 `eth0-dhcp`；一两分钟内 Tailscale 也会经网线连上。
2. 照原来的方式 ssh 进板子：Tailscale 地址不变；也可以从路由器的管理页面查到板子的局域网地址，用它连。
3. 把板载网卡连回来：`nmcli connection up <板载连接名>`。想让它以后都自动连接：`nmcli connection modify <板载连接名> connection.autoconnect yes`。网线够用的话，不连回来也行。

这一条只核对到了配置这一步（配置在、自动获取地址、会自动激活），没有真的插过网线测试；电脑不经路由器直连板子的情况也没有测过。

要把两块网卡并用、带看门狗的原配置整个恢复：重新运行 `install.sh --usb-wifi`。

## USB 网卡的驱动（一次性的）

这块板子的内核（4.14.87）不带这块网卡的驱动。网卡是 Realtek `0bda:c832`（RTL8852CU）。用的是 lwfinger 维护的 [`rtw8852cu`](https://github.com/lwfinger/rtw8852cu)（2024-04-28 的版本 `d256c2ae`），在这块板上要改两处才能编过，改动存在 `usb-wifi-driver.patch`：

- `include/drv_conf.h`：6 GHz 支持写死成开启，而它要求内核 5.4 以上；改成关闭。
- `core/rtw_debug.c`：一条打印编译时间的调试信息用了 `__DATE__`/`__TIME__`，内核的编译选项把它当错误；删掉这一行。

在板子上（源码目录里，内核头文件在 `/lib/modules/$(uname -r)/build`，板子自带 gcc 11 和 make）：

```
patch -p1 < usb-wifi-driver.patch
make -j1 ARCH=arm64 KSRC=/lib/modules/$(uname -r)/build CONFIG_RTW_COUNTRY_CODE=CN modules
install -m 644 8852cu.ko /lib/modules/$(uname -r)/kernel/drivers/net/wireless/
depmod -a $(uname -r)        # 之后开机由 udev 按设备的标识自动加载
modprobe 8852cu              # 当时就生效，不用重启
```

（驱动的 `make install` 在这块板上不能用：安装路径只在它为几个特定平台写的配置文件里有定义。）

在 Windows 上检出源码再拷到板子上时，先把换行符转回 LF（CRLF 的 `Makefile` 会让变量带上回车）。编出来的模块只依赖内核自带的 cfg80211。装好驱动、网卡出现之后，再运行 `install.sh --usb-wifi`。

## 实测

2026-12-22 到 23 日在这块板子上：

- 真实断电重启一次：上电后第 17 秒时钟拨准，第 25 秒 Tailscale 进入运行状态，全程无人操作。
- 看门狗第一次运行：板子在 5 GHz 小区上、到网关丢包 50%，8 秒后回到 2.4 GHz 小区。
- 固定到 2.4 GHz 并关掉省电之后：PC 到 X3 的 ping 60 发 60 收，X3 到网关 50 发 50 收，树莓派到 X3 的 TCP 吞吐 5.84 MB/s。
- USB 网卡：同一个位置收两个小区都是 −35 dBm；在 5 GHz 上保持关联 20 分钟，每秒一次 ping 共 1191 次，丢失 0。
- 两块网卡配合的演练（2026-12-23，装好之后在真机上做的，同时从 PC 每秒 ping 一次板子的 Tailscale 地址，共 280 次，丢失 0）：
  - 手动停掉 USB 网卡的配置：默认路由同一秒改走板载网卡，网关一直可达；看门狗 32 秒后重新激活它，约 1 分钟后流量回到 USB 网卡。期间 PC 只看到一次 1.1 秒的慢响应。
  - 断开板载网卡：流量没有动；看门狗 47 秒后把它拉回来。

## 还没解决的

- **被路由器断开的原因没有证实。** 证据指向路由器的频段引导（树莓派在 5 GHz 上十天里没被断开过；X3 钉在 2.4 GHz 后每小时被断开 6 到 9 次）。验证办法：在路由器上关掉“双频合一 / Smart Connect / 频段引导”，看是否不再断开。
- **USB 网卡插上后，板载天线收到的信号弱了约 10 dB**（−44 到 −54 dBm）。推断是网卡挨着板载天线，遮挡或失谐；没有证实。板载网卡现在是后备，影响不大；要恢复，用一根 USB 延长线把网卡挪开。
- 两块板子之间互相 ping 仍有 5% 到 10% 的小包丢包（两台都是无线，经由路由器转发），原因没有查清。TCP 能扛住，帧流能跑，但对延迟的分位数有影响。
- X3 到 PC 方向的吞吐三块无线链路都卡在 38 Mbit/s 左右，和用哪块网卡无关，原因没有查清（推断是板上 ssh 的加密开销，或者路由器无线到有线方向的上限）。
