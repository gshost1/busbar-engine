// The znver4 binary can use AVX-512 before main, even in the runtime.
// Check the host and OS with baseline instructions before entering libc.
.text
.globl layer_start
.type layer_start,@function
layer_start:
    push %rdx                       // preserve the ELF entry ABI for _start
    mov $1, %eax
    cpuid
    test $0x08000000, %ecx          // OSXSAVE
    jz .Lunsupported
    xor %ecx, %ecx
    xgetbv
    and $0xe6, %eax                 // XMM, YMM, opmask and ZMM state
    cmp $0xe6, %eax
    jne .Lunsupported
    mov $7, %eax
    xor %ecx, %ecx
    cpuid
    and $0xd0030000, %ebx           // AVX-512 F, DQ, CD, BW and VL
    cmp $0xd0030000, %ebx
    jne .Lunsupported
    and $0x802, %ecx                // VBMI and VNNI
    cmp $0x802, %ecx
    jne .Lunsupported
    mov $7, %eax
    mov $1, %ecx
    cpuid
    test $0x20, %eax                // BF16
    jz .Lunsupported
    pop %rdx
    jmp _start
.Lunsupported:
    mov $1, %eax
    mov $2, %edi
    lea .Lreason(%rip), %rsi
    mov $(.Lend-.Lreason), %edx
    syscall
    mov $60, %eax
    mov $2, %edi
    syscall
.size layer_start, .-layer_start
.section .rodata
.Lreason:
    .ascii "layer-native and --head short require AVX-512 VBMI, VNNI and BF16. Use layer-model --head full on other CPUs.\n"
.Lend:
.section .note.GNU-stack,"",@progbits
