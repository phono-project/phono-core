# C ABI 调用规范

`libphono_core` 导出 `interface/phono_api.h` 中声明的异常安全 C ABI。句柄均为不透明类型，所有失败都表示为 `phono_status`；`phono_last_error_message()` 提供线程局部的诊断文本。

## 典型调用流程

1. 用 `phono_engine_create` 加载版本化 `engine_config.json`。
2. 用 `phono_engine_info_json` 一次性检查分词模型可用性和加载诊断。
3. 把原始拼音交给 `phono_engine_segment_pinyin`；响应已经包含合法的 `pinyin_ids`。
4. 使用版本化 `context_manager.json` 创建上下文管理器和会话，再调用 `phono_session_generate`。
5. 用 `phono_session_fill` 提交候选并继续下一轮。

模型包内有可用 segmenter 时，分词接口自动使用 Scorer + Viterbi，否则使用 checked FMM。完整请求和响应 Schema 见[智能拼音分词](pinyin-segmentation.md)。

```c
phono_engine* engine = NULL;
phono_status status = phono_engine_create(model_dir, engine_config_json, &engine);
if (status != PHONO_OK) {
    fprintf(stderr, "%s: %s\n", phono_error_name(status),
            phono_last_error_message());
}

char* result_json = NULL;
status = phono_engine_segment_pinyin(
    engine, "{\"schema_version\":\"1.0\",\"input\":\"nihaoma\"}",
    &result_json);
/* 解析 pinyin_ids 和 invalid_ranges，然后释放 JSON。 */
phono_free(result_json);
```

## 状态码

| 状态 | 含义 |
| --- | --- |
| `PHONO_OK` | 成功 |
| `PHONO_INVALID_ARGUMENT` | 空指针、负数量、非法 ID 等调用错误 |
| `PHONO_CONTEXT_LIMIT_EXCEEDED` | 上下文超过 pre 模型硬上限 |
| `PHONO_PINYIN_LIMIT_EXCEEDED` | 字符或音节窗口超过配置上限 |
| `PHONO_INVALID_PINYIN` | 严格模式不存在合法路径，或安全删除后输入为空 |
| `PHONO_NO_CANDIDATES` | 生成过程没有合法候选 |
| `PHONO_CANCELLED` | 回调中止生成，游标已回滚 |
| `PHONO_MODEL_ERROR` | 模型包加载或模型执行失败 |
| `PHONO_CONFIG_ERROR` | 配置、请求或 Schema 版本无效 |
| `PHONO_STORAGE_ERROR` | 用户词库无法打开、格式不兼容或事务失败 |
| `PHONO_BUSY` | 同一词库已有编码任务，无法重复启动或切换模型 |

`phono_error_name` 返回稳定的符号名。

## 配置与会话

引擎/tokenizer 策略与上下文/会话策略是两份不同的 JSON，见 [运行期配置](core-config.md)。会话不绑定上下文槽位，每个操作都显式接收 `phono_context`，因此一个会话可以驱动多个槽位。生成时不传 `context_ids` 表示复用槽位中的已提交历史。取消回调返回非零时在步骤之间中止，并把 `current_seqlen` 恢复为 `history_seqlen`。

## 内存所有权

- `phono_engine_info_json`、`phono_engine_segment_pinyin` 和 `phono_tokenizer_decode` 返回的字符串用 `phono_free` 释放。
- `phono_tokenizer_encode_context` 返回的数组用 `phono_free` 释放。
- `phono_generate_result` 内部资源用 `phono_generate_result_free` 释放。
- engine、manager、session 句柄用各自的 destroy 函数释放。
- context 句柄从 manager 借用，调用方不得释放。

完整函数列表以 `interface/phono_api.h` 为准。`cli_demo_capi` 与 `ime_demo_capi` 是端到端 C ABI 示例，都会展示选中的分词路由和非法范围。

## 用户词库与动态召回

一个应用实例独占一个可写 SQLite 文件。多个输入会话可以共享其内存索引。发行词典继续通过引擎配置加载，切勿将只读快照用作用户数据库。

1. 用 `phono_lexicon_open` 打开或创建用户数据库。即使没有模型，仍可读写词面、完整拼音和词频。键为 UTF-8 词面与单空格分隔的小写完整拼音。导入旧记录时先将音节间的单引号换成空格。
2. `phono_lexicon_apply` 在一个事务内执行一组操作。SET 设置正整数词频，ADD 增加正整数词频，REMOVE 删除该键。更改词面或读音时，在同一组中删除旧键并插入新键。单纯调频保留编码。
3. `phono_lexicon_bind_model` 绑定引擎的不可变资源。首次加载、切换模型和恢复缓存建议在工作线程执行。编码身份或支持的最大词长变化会使旧编码失效，并重试以前不支持的词。重复绑定同一引擎不会改变索引。切换引擎时已有会话的旧索引停用，请对新会话调用 `phono_session_set_lexicon`。
4. 新词先以 pending 状态保存。由前端在工作线程调用同步的 `phono_lexicon_encode_pending`，建议每批 64 条。它持续处理期间新增的记录。首次绑定时有待编码词则暂停动态召回，完成后自动启用。已启用的索引在日常增量编码期间保持可用，删除立即生效。已开始的生成可能还使用删除前的结果，前端应丢弃过期候选。无需重填历史 KV。

进度回调在每批开始前和完成时收到临时快照，`total = encoded + unsupported + pending`。增删可改变分母。取消回调在每个词前和提交前执行，返回非零得到 `PHONO_CANCELLED`，未提交的一批丢弃，已提交的进度在重新打开后仍可恢复。回调运行在调用线程，均不持有数据库或索引锁，允许查询和增删。词条 ID 不复用，旧任务不会覆盖同名新记录。关闭句柄前先取消并等待任务退出。

`phono_lexicon_info_json` 返回上述计数、编码身份、任务状态 running 及动态索引可用状态 ready。用 `phono_lexicon_list_json` 从 after_id=0 开始按最后一条 ID 分页，读取 id、surface、reading、frequency、state。`phono_lexicon_lookup_json` 按键查询，缺失时返回 JSON null，编码完成时附带 encoding_id 和字节数组 codes。三者结果都用 `phono_free` 释放。unsupported 词条保留供前端规则召回。

自行管理存储的应用可改用 `phono_dynamic_dict_create`、`upsert`、`remove` 和 `clear`，传入同一编码器生成的完整词编码及身份。用 `phono_session_set_dynamic_dict` 绑定。两种会话绑定接口互相替换，传 NULL 解除。会话持有索引的共享引用，释放词库句柄不会使已绑定索引悬空。绑定操作与该会话生成串行执行。动态索引允许并发读取和修改，同一跨度优先考虑动态词，静态重复项只计一次。
