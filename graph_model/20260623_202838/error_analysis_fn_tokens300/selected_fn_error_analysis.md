# Error Analysis: False Negatives

- Predictions: `graph_model/20260623_202838/cwe_detection/checkpoint-best-func_f1.predictions.csv`
- CWE metrics: `graph_model/20260623_202838/cwe_detection/checkpoint-best-func_f1.cwe_metrics.csv`
- Test CSV: `Dataset/Big-vul/test.csv`
- Filter: `label=1`, `pred=0`, `token_count <= 300`, `cwe != UNKNOWN`
- Threshold: `0.9629663825035095`

These samples are vulnerable functions that the model classified as non-vulnerable.

## CWE-404

- CWE metrics: F1=0.7143, precision=0.8333, recall/TPR=0.6250, total=99, positive_total=8, FN=3

### Sample 1: CVE-2017-9059 / index=181333

- Project/File: `linux/net/sunrpc/xprtrdma/svc_rdma_marshal.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=63
- Has flaw line: `True`
- Reason tag: `runtime_state`
- Why it may be missed: Summary/commit text mentions state, timing, locking, initialization, or execution path.
- Vulnerability Classification: DoS
- Summary: The NFSv4 implementation in the Linux kernel through 4.11.1 allows local users to cause a denial of service (resource consumption) by leveraging improper channel callback shutdown when unmounting an NFSv4 filesystem, aka a *module reference and kernel ...
- Commit: Merge tag 'nfsd-4.12' of git://linux-nfs.org/~bfields/linux Pull nfsd updates from Bruce Fields: "Another RDMA update from Chuck Lever, and a bunch of miscellaneous bugfixes" * tag 'nfsd-4.12' of git://linux-nfs.org/~bfields/linux: (26 commits) nfsd: Fix ...
- Flaw line/index: `int chunks)/~/{/~/ ary->wc_discrim = xdr_one;/~/ ary->wc_nchunks = cpu_to_be32(chunks);/~/}` / `1,2,3,4,5`

```c
void svc_rdma_xdr_encode_reply_array(struct rpcrdma_write_array *ary,
				 int chunks)
{
	ary->wc_discrim = xdr_one;
	ary->wc_nchunks = cpu_to_be32(chunks);
}
```

### Sample 2: CVE-2017-9059 / index=181332

- Project/File: `linux/net/sunrpc/xprtrdma/svc_rdma_marshal.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=186
- Has flaw line: `True`
- Reason tag: `runtime_state`
- Why it may be missed: Summary/commit text mentions state, timing, locking, initialization, or execution path.
- Vulnerability Classification: DoS
- Summary: The NFSv4 implementation in the Linux kernel through 4.11.1 allows local users to cause a denial of service (resource consumption) by leveraging improper channel callback shutdown when unmounting an NFSv4 filesystem, aka a *module reference and kernel ...
- Commit: Merge tag 'nfsd-4.12' of git://linux-nfs.org/~bfields/linux Pull nfsd updates from Bruce Fields: "Another RDMA update from Chuck Lever, and a bunch of miscellaneous bugfixes" * tag 'nfsd-4.12' of git://linux-nfs.org/~bfields/linux: (26 commits) nfsd: Fix ...
- Flaw line/index: `struct rpcrdma_msg *rmsgp,/~/ enum rpcrdma_errcode err, __be32 *va)/~/{/~/ __be32 *startp = va;/~/ *va++ = rmsgp->rm_xid;/~/ *va++ = rmsgp->rm_vers;/~/ *va++ = ...` / `1,2,3,4,5,6,7,8,9,10,11,12,13,14,15`

```c
int svc_rdma_xdr_encode_error(struct svcxprt_rdma *xprt,
			      struct rpcrdma_msg *rmsgp,
			      enum rpcrdma_errcode err, __be32 *va)
{
	__be32 *startp = va;
	*va++ = rmsgp->rm_xid;
	*va++ = rmsgp->rm_vers;
	*va++ = xprt->sc_fc_credits;
	*va++ = rdma_error;
	*va++ = cpu_to_be32(err);
	if (err == ERR_VERS) {
		*va++ = rpcrdma_version;
		*va++ = rpcrdma_version;
	}
	return (int)((unsigned long)va - (unsigned long)startp);
}
```

## CWE-19

- CWE metrics: F1=0.7692, precision=1.0000, recall/TPR=0.6250, total=67, positive_total=8, FN=3

### Sample 1: CVE-2016-0808 / index=187989

- Project/File: `Android/libs/minikin/CmapCoverage.cpp`
- Model: label=1, pred=0, prob=0.406347, threshold=0.962966, tokens=59
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: DoS Overflow
- Summary: Integer overflow in the getCoverageFormat12 function in CmapCoverage.cpp in the Minikin library in Android 5.x before 5.1.1 LMY49G and 6.x before 2016-02-01 allows attackers to cause a denial of service (continuous rebooting) via an application that ...
- Commit: Avoid integer overflows in parsing fonts A malformed TTF can cause size calculations to overflow. This patch checks the maximum reasonable value so that the total size fits in 32 bits. It also adds some explicit casting to avoid possible technical ...
- Flaw line/index: `return data[offset] << 24 | data[offset + 1] << 16 | data[offset + 2] << 8 | data[offset + 3];` / `1`

```c
static uint32_t readU32(const uint8_t* data, size_t offset) {
    return data[offset] << 24 | data[offset + 1] << 16 | data[offset + 2] << 8 | data[offset + 3];
}
```

### Sample 2: CVE-2015-8952 / index=183157

- Project/File: `linux/fs/ext2/xattr.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=58
- Has flaw line: `True`
- Reason tag: `resource_lifetime`
- Why it may be missed: Summary/commit text mentions allocation, free, close, reference counting, or lifetime.
- Vulnerability Classification: DoS
- Summary: The mbcache feature in the ext2 and ext4 filesystem implementations in the Linux kernel before 4.6 mishandles xattr block caching, which allows local users to cause a denial of service (soft lockup) via filesystem operations in environments that use many ...
- Commit: ext2: convert to mbcache2 The conversion is generally straightforward. We convert filesystem from a global cache to per-fs one. Similarly to ext4 the tricky part is that xattr block corresponding to found mbcache entry can get freed before we get buffer ...
- Flaw line/index: `ext2_xattr_cache = mb_cache_create("ext2_xattr", 6);/~/ if (!ext2_xattr_cache)/~/ return -ENOMEM;/~/ return 0;` / `2,3,4,5`

```c
init_ext2_xattr(void)
{
	ext2_xattr_cache = mb_cache_create("ext2_xattr", 6);
	if (!ext2_xattr_cache)
		return -ENOMEM;
	return 0;
}
```

## CWE-310

- CWE metrics: F1=0.7778, precision=0.7778, recall/TPR=0.7778, total=161, positive_total=9, FN=2

### Sample 1: CVE-2019-12904 / index=183386

- Project/File: `libgcrypt/cipher/rijndael.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=29
- Has flaw line: `True`
- Reason tag: `runtime_state`
- Why it may be missed: Summary/commit text mentions state, timing, locking, initialization, or execution path.
- Vulnerability Classification: 
- Summary: In Libgcrypt 1.8.4, the C implementation of AES is vulnerable to a flush-and-reload side-channel attack because physical addresses are available to other processes. (The C implementation is used on platforms where an assembly-language implementation is ...
- Commit: AES: move look-up tables to .data section and unshare between processes * cipher/rijndael-internal.h (ATTR_ALIGNED_64): New. * cipher/rijndael-tables.h (encT): Move to 'enc_tables' structure. (enc_tables): New structure for encryption table with counters ...
- Flaw line/index: `prefetch_table((const void *)encT, sizeof(encT));` / `2`

```c
static void prefetch_enc(void)
{
  prefetch_table((const void *)encT, sizeof(encT));
}
```

### Sample 2: CVE-2016-1618 / index=186207

- Project/File: `Chrome/third_party/WebKit/Source/platform/TestingPlatformSupport.cpp`
- Model: label=1, pred=0, prob=0.838537, threshold=0.962966, tokens=25
- Has flaw line: `False`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: 
- Summary: Blink, as used in Google Chrome before 48.0.2564.82, does not ensure that a proper cryptographicallyRandomValues random number generator is used, which makes it easier for remote attackers to defeat cryptographic protection mechanisms via unspecified vectors.
- Commit: Add assertions that the empty Platform::cryptographicallyRandomValues() overrides are not being used. These implementations are not safe and look scary if not accompanied by an assertion. Also one of the comments was incorrect. BUG=552749 Review URL: ...
- Flaw line/index: `` / ``

```c
void TestingPlatformSupport::cryptographicallyRandomValues(unsigned char* buffer, size_t length)
 {
 }
```

## CWE-416

- CWE metrics: F1=0.8529, precision=0.9667, recall/TPR=0.7632, total=1059, positive_total=38, FN=9

### Sample 1: CVE-2017-5091 / index=186275

- Project/File: `Chrome/content/browser/indexed_db/indexed_db_cursor.cc`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=29
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: 
- Summary: A use after free in IndexedDB in Google Chrome prior to 60.0.3112.78 for Linux, Android, Windows, and Mac allowed a remote attacker to perform an out of bounds memory read via a crafted HTML page.
- Commit: [IndexedDB] Fix Cursor UAF If the connection is closed before we return a cursor, it dies in IndexedDBCallbacks::IOThreadHelper::SendSuccessCursor. It's deleted on the correct thread, but we also need to makes sure to remove it from its transaction. To ...
- Flaw line/index: `if (transaction_)/~/ transaction_->UnregisterOpenCursor(this);/~/}` / `1,2,3`

```c
void IndexedDBCursor::RemoveCursorFromTransaction() {
  if (transaction_)
    transaction_->UnregisterOpenCursor(this);
}
```

### Sample 2: CVE-2017-18218 / index=182575

- Project/File: `linux/drivers/net/ethernet/hisilicon/hns/hns_enet.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=174
- Has flaw line: `True`
- Reason tag: `runtime_state`
- Why it may be missed: Summary/commit text mentions state, timing, locking, initialization, or execution path.
- Vulnerability Classification: DoS
- Summary: In drivers/net/ethernet/hisilicon/hns/hns_enet.c in the Linux kernel before 4.13, local users can cause a denial of service (use-after-free and BUG) or possibly have unspecified other impact by leveraging differences in skb handling between ...
- Commit: net: hns: Fix a skb used after free bug skb maybe freed in hns_nic_net_xmit_hw() and return NETDEV_TX_OK, which cause hns_nic_net_xmit to use a freed skb. BUG: KASAN: use-after-free in hns_nic_net_xmit_hw+0x62c/0x940... [17659.112635] ...
- Flaw line/index: `int ret;/~/ ret = hns_nic_net_xmit_hw(ndev, skb,/~/ &tx_ring_data(priv, skb->queue_mapping));/~/ if (ret == NETDEV_TX_OK) {/~/ netif_trans_update(ndev);/~/ ndev->stats.tx_bytes ...` / `4,7,8,9,10,11,12,13,14`

```c
static netdev_tx_t hns_nic_net_xmit(struct sk_buff *skb,
struct net_device *ndev)
{
struct hns_nic_priv *priv = netdev_priv(ndev);
	int ret;

assert(skb->queue_mapping < ndev->ae_handle->q_num);
	ret = hns_nic_net_xmit_hw(ndev, skb,
				  &tx_ring_data(priv, skb->queue_mapping));
	if (ret == NETDEV_TX_OK) {
		netif_trans_update(ndev);
		ndev->stats.tx_bytes += skb->len;
		ndev->stats.tx_packets++;
	}
	return (netdev_tx_t)ret;
}
```

## CWE-399

- CWE metrics: F1=0.9009, precision=0.9434, recall/TPR=0.8621, total=1490, positive_total=58, FN=8

### Sample 1: CVE-2012-2823 / index=184586

- Project/File: `Chrome/chrome/test/gpu/gpu_feature_browsertest.cc`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=47
- Has flaw line: `True`
- Reason tag: `resource_lifetime`
- Why it may be missed: Summary/commit text mentions allocation, free, close, reference counting, or lifetime.
- Vulnerability Classification: DoS
- Summary: Use-after-free vulnerability in Google Chrome before 20.0.1132.43 allows remote attackers to cause a denial of service or possibly have unspecified other impact via vectors related to SVG resources.
- Commit: Revert 124346 - Add basic threaded compositor test to gpu_feature_browsertest.cc BUG=113159 Review URL: http://codereview.chromium.org/9509001 TBR=jbates@chromium.org Review URL: https://chromiumcodereview.appspot.com/9561011 git-svn-id: ...
- Flaw line/index: `GpuFeatureTest::SetUpCommandLine(command_line);/~/ command_line->AppendSwitch(switches::kEnableThreadedCompositing);/~/ }` / `1,2,3`

```c
virtual void SetUpCommandLine(CommandLine* command_line) {
    GpuFeatureTest::SetUpCommandLine(command_line);
    command_line->AppendSwitch(switches::kEnableThreadedCompositing);
  }
```

### Sample 2: CVE-2013-0839 / index=185187

- Project/File: `Chrome/chrome/browser/chromeos/gdata/gdata_files.cc`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=121
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: DoS
- Summary: Use-after-free vulnerability in Google Chrome before 24.0.1312.56 allows remote attackers to cause a denial of service or possibly have unspecified other impact via vectors related to the handling of fonts in CANVAS elements.
- Commit: Remove parent* arg from GDataEntry ctor. * Remove static FromDocumentEntry from GDataEntry, GDataFile, GDataDirectory. Replace with InitFromDocumentEntry. * Move common code from GDataFile::InitFromDocumentEntry and GDataDirectory::InitFromDocumentEntry to ...
- Flaw line/index: `GDataDirectory* parent,/~/ DocumentEntry* doc,/~/ GDataDirectoryService* directory_service) {/~/ DCHECK(doc);/~/ if (doc->is_folder())/~/ return ...` / `1,2,3,4,5,6,7,8,9,10`

```c
GDataEntry* GDataEntry::FromDocumentEntry(
    GDataDirectory* parent,
    DocumentEntry* doc,
    GDataDirectoryService* directory_service) {
  DCHECK(doc);
  if (doc->is_folder())
    return GDataDirectory::FromDocumentEntry(parent, doc, directory_service);
  else if (doc->is_hosted_document() || doc->is_file())
    return GDataFile::FromDocumentEntry(parent, doc, directory_service);
  return NULL;
}
```

## CWE-362

- CWE metrics: F1=0.9057, precision=0.9600, recall/TPR=0.8571, total=611, positive_total=28, FN=4

### Sample 1: CVE-2019-5796 / index=187023

- Project/File: `Chrome/extensions/browser/guest_view/extensions_guest_view_message_filter.cc`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=33
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: 
- Summary: Data race in extensions guest view in Google Chrome prior to 73.0.3683.75 allowed a remote attacker to potentially exploit heap corruption via a crafted HTML page.
- Commit: [GuestView] - Introduce MimeHandlerViewAttachHelper This CL is for the most part a mechanical change which extracts almost all the frame-based MimeHandlerView code out of ExtensionsGuestViewMessageFilter. This change both removes the current clutter form ...
- Flaw line/index: `static base::NoDestructor<ProcessIdToFilterMap> instance;/~/ return instance.get();/~/}` / `1,2,3`

```c
ProcessIdToFilterMap* GetProcessIdToFilterMap() {
  static base::NoDestructor<ProcessIdToFilterMap> instance;
  return instance.get();
}
```

### Sample 2: CVE-2011-1768 / index=179053

- Project/File: `linux/net/ipv6/xfrm6_tunnel.c`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=34
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: DoS
- Summary: The tunnels implementation in the Linux kernel before 2.6.34, when tunnel functionality is configured as a module, allows remote attackers to cause a denial of service (OOPS) by sending a packet during module loading.
- Commit: tunnels: fix netns vs proto registration ordering Same stuff as in ip_gre patch: receive hook can be called before netns setup is done, oopsing in net_generic(). Signed-off-by: Alexey Dobriyan <adobriyan@gmail.com> Signed-off-by: David S. Miller ...
- Flaw line/index: `{/~/ kmem_cache_destroy(xfrm6_tunnel_spi_kmem);/~/}` / `1,2,3`

```c
static void xfrm6_tunnel_spi_fini(void)
{
	kmem_cache_destroy(xfrm6_tunnel_spi_kmem);
}
```

## CWE-264

- CWE metrics: F1=0.9200, precision=0.9388, recall/TPR=0.9020, total=1262, positive_total=51, FN=5

### Sample 1: CVE-2016-1636 / index=186120

- Project/File: `Chrome/webrunner/browser/frame_impl.cc`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=70
- Has flaw line: `True`
- Reason tag: `runtime_state`
- Why it may be missed: Summary/commit text mentions state, timing, locking, initialization, or execution path.
- Vulnerability Classification: Bypass
- Summary: The PendingScript::notifyFinished function in WebKit/Source/core/dom/PendingScript.cpp in Google Chrome before 49.0.2623.75 relies on memory-cache information about integrity-check occurrences instead of integrity-check successes, which allows remote ...
- Commit: [fuchsia] Implement browser tests for WebRunner Context service. Tests may interact with the WebRunner FIDL services and the underlying browser objects for end to end testing of service and browser functionality. * Add a browser test launcher main() for ...
- Flaw line/index: `chromium::web::FrameObserverPtr observer)/~/ : web_contents_(std::move(web_contents)), observer_(std::move(observer)) {/~/ Observe(web_contents.get());` / `1,2,3`

```c
FrameImpl::FrameImpl(std::unique_ptr<content::WebContents> web_contents,
                     chromium::web::FrameObserverPtr observer)
    : web_contents_(std::move(web_contents)), observer_(std::move(observer)) {
  Observe(web_contents.get());
}
```

### Sample 2: CVE-2016-2416 / index=188254

- Project/File: `Android/libs/gui/BufferQueueConsumer.cpp`
- Model: label=1, pred=0, prob=0.000001, threshold=0.962966, tokens=32
- Has flaw line: `True`
- Reason tag: `policy_context`
- Why it may be missed: Summary/commit text mentions permissions, authentication, authorization, bypass, or access policy.
- Vulnerability Classification: Bypass +Info
- Summary: libs/gui/BufferQueueConsumer.cpp in mediaserver in Android 4.x before 4.4.4, 5.0.x before 5.0.2, 5.1.x before 5.1.1, and 6.x before 2016-04-01 does not check for the android.permission.DUMP permission, which allows attackers to obtain sensitive ...
- Commit: BQ: Add permission check to BufferQueueConsumer::dump Bug 27046057 Change-Id: Id7bd8cf95045b497943ea39dde49e877aa6f5c4e
- Flaw line/index: `mCore->dump(result, prefix);` / `1`

```c
void BufferQueueConsumer::dump(String8& result, const char* prefix) const {
    mCore->dump(result, prefix);
}
```

## CWE-20

- CWE metrics: F1=0.9209, precision=0.9706, recall/TPR=0.8761, total=2110, positive_total=113, FN=14

### Sample 1: CVE-2011-2875 / index=183796

- Project/File: `Chrome/third_party/WebKit/Source/WebCore/Modules/mediastream/RTCPeerConnection.cpp`
- Model: label=1, pred=0, prob=0.007495, threshold=0.962966, tokens=175
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: DoS
- Summary: Google V8, as used in Google Chrome before 14.0.835.163, does not properly perform object sealing, which allows remote attackers to cause a denial of service or possibly have unspecified other impact via vectors that leverage *type confusion.*
- Commit: Unreviewed, rolling out r127612, r127660, and r127664. http://trac.webkit.org/changeset/127612 http://trac.webkit.org/changeset/127660 http://trac.webkit.org/changeset/127664 https://bugs.webkit.org/show_bug.cgi?id=95920 Source/Platform: * Platform.gypi: * ...
- Flaw line/index: `{/~/ if (m_readyState == ReadyStateClosing || m_readyState == ReadyStateClosed) {/~/ ec = INVALID_STATE_ERR;/~/ return;/~/ }/~/ RefPtr<RTCSessionDescription> sessionDescription ...` / `1,2,3,4,5,6,7,8,9,10,11,12,13`

```c
void RTCPeerConnection::setRemoteDescription(PassRefPtr<RTCSessionDescription> prpSessionDescription, PassRefPtr<VoidCallback> successCallback, PassRefPtr<RTCErrorCallback> errorCallback, ExceptionCode& ec)
{
    if (m_readyState == ReadyStateClosing || m_readyState == ReadyStateClosed) {
        ec = INVALID_STATE_ERR;
        return;
    }
    RefPtr<RTCSessionDescription> sessionDescription = prpSessionDescription;
    if (!sessionDescription) {
        ec = TYPE_MISMATCH_ERR;
        return;
    }
    RefPtr<RTCVoidRequestImpl> request = RTCVoidRequestImpl::create(scriptExecutionContext(), successCallback, errorCallback);
    m_peerHandler->setRemoteDescription(request.release(), sessionDescription->descriptor());
}
```

### Sample 2: CVE-2014-9907 / index=182079

- Project/File: `ImageMagick/coders/dds.c`
- Model: label=1, pred=0, prob=0.659010, threshold=0.962966, tokens=95
- Has flaw line: `True`
- Reason tag: `external_input`
- Why it may be missed: Summary/commit text mentions crafted, malformed, remote, packet, file, or parser input.
- Vulnerability Classification: DoS
- Summary: coders/dds.c in ImageMagick allows remote attackers to cause a denial of service via a crafted DDS file.
- Commit: Added extra EOF check and some minor refactoring.
- Flaw line/index: `value->x = MinF(1.0f,MaxF(0.0f,value->x));/~/ value->y = MinF(1.0f,MaxF(0.0f,value->y));/~/ value->z = MinF(1.0f,MaxF(0.0f,value->z));` / `2,3,4`

```c
static inline void VectorClamp3(DDSVector3 *value)
{
  value->x = MinF(1.0f,MaxF(0.0f,value->x));
  value->y = MinF(1.0f,MaxF(0.0f,value->y));
  value->z = MinF(1.0f,MaxF(0.0f,value->z));
}
```
